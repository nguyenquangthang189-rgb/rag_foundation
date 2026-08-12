"""
Test per_query_retrieval() (Hybrid Search Buổi 08 chạy trên từng query) và
cross_query_rrf() (fusion rank-based thứ hai, xuyên suốt các query).

per_query_retrieval dùng Chroma tạm + embed_fn mock (không gọi Gemini).
cross_query_rrf dùng dữ liệu tính tay để kiểm chứng công thức.
"""

import tempfile
import unittest

from _common import (  # noqa: E402
    TEST_CONFIG, load_fixture_chunks, doc_key, query_key,
    make_lookup_embed_fn, index_chunks_into_chroma,
)
import hierarchical_rag as hier  # noqa: E402
import rag  # noqa: E402


class TestCrossQueryRRFFormula(unittest.TestCase):
    def setUp(self):
        self.config = dict(TEST_CONFIG, multi_query_rrf_k=60, multi_query_original_weight=2.0,
                            multi_query_variant_weight=1.0)
        self.query_set = {
            "queries": [
                {"query_id": "Q0", "text": "q0", "origin": "original", "focus": "original_intent"},
                {"query_id": "Q1", "text": "q1", "origin": "generated", "focus": "paraphrase"},
            ]
        }

    def _rec(self, cid, source="S", page=1):
        return {"chunk_id": cid, "text": f"text-{cid}", "source": source, "page_start": page, "page_end": page}

    def test_01_hand_calculated_scores(self):
        per_query_results = {
            "Q0": [self._rec("c1"), self._rec("c2")],  # rank1, rank2
            "Q1": [self._rec("c2"), self._rec("c3")],  # rank1, rank2
        }
        fused = hier.cross_query_rrf(self.query_set, per_query_results, self.config)
        by_id = {e["child_id"]: e for e in fused}

        expected_c1 = 2.0 / (60 + 1)
        expected_c2 = 2.0 / (60 + 2) + 1.0 / (60 + 1)
        expected_c3 = 1.0 / (60 + 2)

        self.assertAlmostEqual(by_id["c1"]["multi_query_rrf_score"], expected_c1, places=9)
        self.assertAlmostEqual(by_id["c2"]["multi_query_rrf_score"], expected_c2, places=9)
        self.assertAlmostEqual(by_id["c3"]["multi_query_rrf_score"], expected_c3, places=9)

    def test_02_ranking_order_by_score_desc(self):
        per_query_results = {
            "Q0": [self._rec("c1"), self._rec("c2")],
            "Q1": [self._rec("c2"), self._rec("c3")],
        }
        fused = hier.cross_query_rrf(self.query_set, per_query_results, self.config)
        self.assertEqual([e["child_id"] for e in fused], ["c2", "c1", "c3"])
        self.assertEqual([e["multi_query_rank"] for e in fused], [1, 2, 3])

    def test_03_support_query_count_and_ids(self):
        per_query_results = {
            "Q0": [self._rec("c1"), self._rec("c2")],
            "Q1": [self._rec("c2"), self._rec("c3")],
        }
        fused = hier.cross_query_rrf(self.query_set, per_query_results, self.config)
        by_id = {e["child_id"]: e for e in fused}
        self.assertEqual(by_id["c2"]["support_query_count"], 2)
        self.assertEqual(sorted(by_id["c2"]["support_query_ids"]), ["Q0", "Q1"])
        self.assertEqual(by_id["c1"]["support_query_count"], 1)

    def test_04_metadata_conflict_raises(self):
        per_query_results = {
            "Q0": [self._rec("c1", source="Nguon A")],
            "Q1": [self._rec("c1", source="Nguon B")],
        }
        with self.assertRaises(rag.RetrievalError):
            hier.cross_query_rrf(self.query_set, per_query_results, self.config)

    def test_05_only_original_weight_used_when_variant_weight_zero(self):
        config = dict(self.config, multi_query_variant_weight=0.0)
        per_query_results = {
            "Q0": [self._rec("c1")],
            "Q1": [self._rec("c1")],
        }
        fused = hier.cross_query_rrf(self.query_set, per_query_results, config)
        # c1 chỉ nhận điểm từ Q0 (weight variant = 0)
        self.assertAlmostEqual(fused[0]["multi_query_rrf_score"], 2.0 / 61, places=9)

    def test_06_empty_per_query_results_returns_empty(self):
        fused = hier.cross_query_rrf(self.query_set, {}, self.config)
        self.assertEqual(fused, [])

    def test_07_single_query_result_still_works(self):
        per_query_results = {"Q0": [self._rec("c1"), self._rec("c2")]}
        fused = hier.cross_query_rrf(self.query_set, per_query_results, self.config)
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["child_id"], "c1")


class TestPerQueryRetrieval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = self.tmp.name
        self.chunks = load_fixture_chunks("hierarchical")

    def tearDown(self):
        self.tmp.cleanup()

    def _mapping_for_all_queries(self, questions):
        dim = TEST_CONFIG["embedding_dim"]
        mapping = {}
        for i, c in enumerate(self.chunks):
            vec = [0.0] * dim
            vec[0] = 1.0 - (i * 0.05)
            vec[1] = i * 0.05 + 0.01
            mapping[doc_key(c["source"], c["text"])] = vec
        for q in questions:
            qv = [0.0] * dim
            qv[0] = 1.0
            mapping[query_key(q)] = qv
        return mapping

    def test_10_executes_hybrid_search_per_query(self):
        query_set = {
            "queries": [
                {"query_id": "Q0", "text": "Điều 7 quy định gì?", "origin": "original", "focus": "original_intent"},
                {"query_id": "Q1", "text": "Nội dung Điều 7 là gì?", "origin": "generated", "focus": "paraphrase"},
            ]
        }
        embed_fn = make_lookup_embed_fn(
            self._mapping_for_all_queries(["Điều 7 quy định gì?", "Nội dung Điều 7 là gì?"])
        )
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)
        config = dict(TEST_CONFIG, per_query_candidates=5)

        per_query_results, per_query_trace, failed = hier.per_query_retrieval(
            query_set, "hierarchical", config, storage_path=self.storage_path,
            embed_fn=embed_fn, chunks=self.chunks,
        )
        self.assertEqual(set(per_query_results.keys()), {"Q0", "Q1"})
        self.assertEqual(failed, [])
        for qid, results in per_query_results.items():
            self.assertLessEqual(len(results), 5)
            self.assertIn("result_count", per_query_trace[qid])

    def test_11_q0_failure_raises_but_variant_failure_continues(self):
        query_set = {
            "queries": [
                {"query_id": "Q0", "text": "Điều 7 quy định gì?", "origin": "original", "focus": "original_intent"},
                {"query_id": "Q1", "text": "biến thể lỗi", "origin": "generated", "focus": "paraphrase"},
            ]
        }
        embed_fn = make_lookup_embed_fn(
            self._mapping_for_all_queries(["Điều 7 quy định gì?"])  # thiếu mapping cho Q1 -> lỗi khi embed Q1
        )
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)
        config = dict(TEST_CONFIG, per_query_candidates=5)

        per_query_results, per_query_trace, failed = hier.per_query_retrieval(
            query_set, "hierarchical", config, storage_path=self.storage_path,
            embed_fn=embed_fn, chunks=self.chunks,
        )
        self.assertIn("Q0", per_query_results)
        self.assertNotIn("Q1", per_query_results)
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["query_id"], "Q1")

    def test_12_q0_failure_raises_retrieval_error(self):
        query_set = {
            "queries": [
                {"query_id": "Q0", "text": "câu hỏi không có trong mapping", "origin": "original", "focus": "original_intent"},
            ]
        }
        embed_fn = make_lookup_embed_fn(self._mapping_for_all_queries([]))  # Q0 sẽ lỗi
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)
        config = dict(TEST_CONFIG, per_query_candidates=5)

        with self.assertRaises(rag.RetrievalError):
            hier.per_query_retrieval(
                query_set, "hierarchical", config, storage_path=self.storage_path,
                embed_fn=embed_fn, chunks=self.chunks,
            )

    def test_13_per_query_candidates_caps_result_count(self):
        query_set = {"queries": [{"query_id": "Q0", "text": "Điều 7 quy định gì?", "origin": "original", "focus": "original_intent"}]}
        embed_fn = make_lookup_embed_fn(self._mapping_for_all_queries(["Điều 7 quy định gì?"]))
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)
        config = dict(TEST_CONFIG, per_query_candidates=2)

        per_query_results, _, _ = hier.per_query_retrieval(
            query_set, "hierarchical", config, storage_path=self.storage_path,
            embed_fn=embed_fn, chunks=self.chunks,
        )
        self.assertLessEqual(len(per_query_results["Q0"]), 2)


if __name__ == "__main__":
    unittest.main()
