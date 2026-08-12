"""
Test answer() 4 mode (single_flat/multi_flat/single_parent/multi_parent) +
compare() — pipeline wiring end-to-end, không gọi Chroma/Gemini/reranker thật.
"""

import tempfile
import unittest
from pathlib import Path

from _common import (  # noqa: E402
    TEST_CONFIG, load_fixture_chunks, hash_embed_fn,
    index_chunks_into_chroma, build_hier_store,
    fixed_query_generator_fn, failing_query_generator_fn,
)
import hierarchical_rag as hier  # noqa: E402
import rag  # noqa: E402


def _fake_generate_fn(calls):
    def _fn(prompt, config):
        calls.append(prompt)
        return "Đây là câu trả lời có căn cứ [E1] và tham chiếu [P1]."
    return _fn


def _score_by_exact_text(target_text, high=6.0, low=-6.0):
    def _fn(question, texts, config):
        return [high if t == target_text else low for t in texts]
    return _fn


def _constant_score(value):
    def _fn(question, texts, config):
        return [value for _ in texts]
    return _fn


class AnswerModesTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = str(Path(self.tmp.name) / "chroma")
        self.hier_dir = Path(self.tmp.name) / "hierarchy"
        self.chunks = load_fixture_chunks("hierarchical")  # h1..h5
        self.config = dict(
            TEST_CONFIG,
            multi_query_count=1, multi_query_max_chars=300, multi_query_temperature=0.0,
            multi_query_original_weight=1.0, multi_query_variant_weight=1.0, multi_query_rrf_k=60,
            per_query_candidates=10,
            parent_max_chars=2000, parent_score_child_limit=5, parent_rrf_k=60,
            parent_candidates=10, final_parent_top_k=3, total_context_max_chars=5000,
            bm25_candidates=20, semantic_candidates=20, rrf_k=60,
            rerank_candidates=20, final_top_k=3, rerank_min_score=0.5,
        )
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", self.config, embed_fn=hash_embed_fn)
        build_hier_store(self.hier_dir, self.chunks, self.config)
        self.h1_text = next(c["text"] for c in self.chunks if c["chunk_id"] == "h1")
        self.variant_gen = fixed_query_generator_fn([{"text": "Nội dung Điều 7 quy định gì?", "focus": "paraphrase"}])

    def tearDown(self):
        self.tmp.cleanup()

    def _answer(self, question, mode, score_fn, generate_fn=None, query_gen=None, hierarchy_dir=None):
        calls = []
        gfn = generate_fn or _fake_generate_fn(calls)
        result = hier.answer(
            question, mode=mode, strategy="hierarchical", config=self.config,
            storage_path=self.storage_path, chunks_dir=None,
            hierarchy_dir=hierarchy_dir if hierarchy_dir is not None else self.hier_dir,
            embed_fn=hash_embed_fn, generate_fn=gfn,
            query_generator_fn=query_gen or self.variant_gen,
            rerank_score_fn=score_fn, chunks=self.chunks, query_cache={},
        )
        return result, calls


class TestFourModesAnswered(AnswerModesTestBase):
    def test_01_single_flat_answered(self):
        result, calls = self._answer(
            "Điều 7 quy định gì?", "single_flat", _score_by_exact_text(self.h1_text),
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["mode"], "single_flat")
        self.assertTrue(any(ev["chunk_id"] == "h1" for ev in result["accepted_evidence"]))
        self.assertEqual(len(calls), 1)
        self.assertTrue(any(c["evidence_id"] == "E1" for c in result["citations"]))
        self.assertEqual(result["trace"]["generation_api_calls"], 1)

    def test_02_single_parent_answered(self):
        result, calls = self._answer(
            "Điều 7 quy định gì?", "single_parent", _constant_score(6.0),
        )
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["parent_candidates"])
        self.assertTrue(any(c["evidence_id"] == "P1" for c in result["citations"]))
        self.assertEqual(result["trace"]["generation_api_calls"], 1)

    def test_03_multi_flat_answered(self):
        result, calls = self._answer(
            "Điều 7 quy định gì?", "multi_flat", _score_by_exact_text(self.h1_text),
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(len(result["query_set"]["queries"]), 2)  # Q0 + 1 variant
        self.assertEqual(result["trace"]["generation_api_calls"], 2)  # expansion + answer

    def test_04_multi_parent_answered_default_mode(self):
        result, calls = self._answer(
            "Điều 7 quy định gì?", "multi_parent", _constant_score(6.0),
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["trace"]["generation_api_calls"], 2)
        self.assertGreaterEqual(result["trace"]["unique_parent_count"], 1)


class TestAnswerEdgeCases(AnswerModesTestBase):
    def test_10_insufficient_evidence_no_generation_call(self):
        result, calls = self._answer(
            "Điều 7 quy định gì?", "single_flat", _constant_score(-10.0),
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(calls, [])
        self.assertIn("Không tìm thấy đủ thông tin", result["answer"])

    def test_11_query_generation_unavailable_for_multi_mode(self):
        result, calls = self._answer(
            "Điều 7 quy định gì?", "multi_flat", _score_by_exact_text(self.h1_text),
            query_gen=failing_query_generator_fn(RuntimeError("lỗi giả lập")),
        )
        self.assertEqual(result["status"], "query_generation_unavailable")
        self.assertEqual(calls, [])

    def test_12_hierarchy_not_ready_for_parent_mode(self):
        empty_dir = Path(self.tmp.name) / "no-such-hierarchy"
        result, calls = self._answer(
            "Điều 7 quy định gì?", "single_parent", _constant_score(6.0), hierarchy_dir=empty_dir,
        )
        self.assertEqual(result["status"], "hierarchy_not_ready")
        self.assertEqual(calls, [])

    def test_13_hierarchy_not_ready_does_not_affect_flat_modes(self):
        empty_dir = Path(self.tmp.name) / "no-such-hierarchy"
        result, calls = self._answer(
            "Điều 7 quy định gì?", "single_flat", _score_by_exact_text(self.h1_text), hierarchy_dir=empty_dir,
        )
        self.assertEqual(result["status"], "answered")

    def test_14_reranker_unavailable_flat(self):
        def bad_score_fn(question, texts, config):
            return [0.1]  # sai số lượng so với candidates

        result, calls = self._answer("Điều 7 quy định gì?", "single_flat", bad_score_fn)
        self.assertEqual(result["status"], "reranker_unavailable")
        self.assertEqual(calls, [])

    def test_15_reranker_unavailable_parent(self):
        def bad_score_fn(question, texts, config):
            return [0.1, 0.2]  # parent mode chỉ có 1 parent -> sai số lượng

        result, calls = self._answer("Điều 7 quy định gì?", "single_parent", bad_score_fn)
        self.assertEqual(result["status"], "reranker_unavailable")
        self.assertEqual(calls, [])

    def test_16_invalid_mode_raises(self):
        with self.assertRaises(rag.RetrievalError):
            hier.answer(
                "Điều 7 quy định gì?", mode="not_a_real_mode", strategy="hierarchical",
                config=self.config, storage_path=self.storage_path, hierarchy_dir=self.hier_dir,
                embed_fn=hash_embed_fn, chunks=self.chunks,
            )

    def test_17_empty_question_raises(self):
        with self.assertRaises(rag.RetrievalError):
            hier.answer(
                "   ", mode="single_flat", strategy="hierarchical", config=self.config,
                storage_path=self.storage_path, embed_fn=hash_embed_fn, chunks=self.chunks,
            )

    def test_18_generation_exception_sets_retrieval_only(self):
        def boom(prompt, config):
            raise RuntimeError("Gemini generation lỗi giả lập")

        result, _ = self._answer(
            "Điều 7 quy định gì?", "single_flat", _score_by_exact_text(self.h1_text), generate_fn=boom,
        )
        self.assertEqual(result["status"], "retrieval_only")

    def test_19_empty_generation_output_sets_retrieval_only(self):
        result, _ = self._answer(
            "Điều 7 quy định gì?", "single_flat", _score_by_exact_text(self.h1_text),
            generate_fn=lambda p, c: "   ",
        )
        self.assertEqual(result["status"], "retrieval_only")


class TestCompare(AnswerModesTestBase):
    def test_20_compare_never_calls_final_answer_generation(self):
        # compare() không sinh câu trả lời cuối cùng — nhưng mode multi_* vẫn có
        # 1 lệnh gọi generation cho BƯỚC QUERY EXPANSION (không phải answer).
        # Cả hai mode multi dùng CHUNG 1 query_cache nội bộ của compare() nên
        # chỉ tốn đúng 1 lệnh gọi expansion cho toàn bộ compare(), không phải 2.
        result = hier.compare(
            "Điều 7 quy định gì?", strategy="hierarchical", config=self.config,
            storage_path=self.storage_path, hierarchy_dir=self.hier_dir,
            embed_fn=hash_embed_fn, query_generator_fn=self.variant_gen,
            rerank_score_fn=_constant_score(6.0), chunks=self.chunks,
        )
        self.assertEqual({r["mode"] for r in result["rows"]}, set(hier.VALID_MODES))
        by_mode = {r["mode"]: r for r in result["rows"]}
        self.assertEqual(by_mode["single_flat"]["generation_api_calls"], 0)
        self.assertEqual(by_mode["single_parent"]["generation_api_calls"], 0)
        # multi_flat chạy trước (thứ tự VALID_MODES) -> gọi expansion 1 lần (cache miss).
        self.assertEqual(by_mode["multi_flat"]["generation_api_calls"], 1)
        # multi_parent chạy sau, dùng chung query_cache trong compare() -> cache hit -> 0.
        self.assertEqual(by_mode["multi_parent"]["generation_api_calls"], 0)

    def test_21_compare_reports_unit_type_per_mode(self):
        result = hier.compare(
            "Điều 7 quy định gì?", strategy="hierarchical", config=self.config,
            storage_path=self.storage_path, hierarchy_dir=self.hier_dir,
            embed_fn=hash_embed_fn, query_generator_fn=self.variant_gen,
            rerank_score_fn=_constant_score(6.0), chunks=self.chunks,
        )
        by_mode = {r["mode"]: r for r in result["rows"]}
        self.assertEqual(by_mode["single_flat"]["unit_type"], "child")
        self.assertEqual(by_mode["multi_flat"]["unit_type"], "child")
        self.assertEqual(by_mode["single_parent"]["unit_type"], "parent")
        self.assertEqual(by_mode["multi_parent"]["unit_type"], "parent")


if __name__ == "__main__":
    unittest.main()
