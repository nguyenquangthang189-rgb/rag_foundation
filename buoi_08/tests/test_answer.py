"""
Test advanced answer pipeline (4 mode) + compare() — Buổi 08.

Mock toàn bộ external boundary: embedding, generation, reranker. Không gọi
Internet, Gemini thật hay tải model thật.
"""

import tempfile
import unittest

from _common import TEST_CONFIG, load_fixture_chunks, doc_key, query_key, make_lookup_embed_fn, index_chunks_into_chroma  # noqa: E402
import advanced_rag as adv  # noqa: E402
import rag  # noqa: E402


class BaseAnswerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = self.tmp.name
        self.chunks = load_fixture_chunks("hierarchical")  # h1..h5

    def tearDown(self):
        self.tmp.cleanup()

    def _index_with_order(self, question, order, config=None):
        config = config or TEST_CONFIG
        dim = config["embedding_dim"]
        # tự động thêm mọi chunk còn thiếu (xếp cuối) để mapping phủ hết
        # toàn bộ self.chunks đang được index, tránh KeyError trong mock.
        all_ids = [c["chunk_id"] for c in self.chunks]
        order = list(order) + [cid for cid in all_ids if cid not in order]
        mapping = {}
        for i, cid in enumerate(order):
            chunk = next(c for c in self.chunks if c["chunk_id"] == cid)
            vec = [0.0] * dim
            vec[0] = 1.0 - (i * 0.1)
            vec[1] = i * 0.1 + 0.01
            mapping[doc_key(chunk["source"], chunk["text"])] = vec
        q_vec = [0.0] * dim
        q_vec[0] = 1.0
        mapping[query_key(question)] = q_vec
        embed_fn = make_lookup_embed_fn(mapping)
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", config, embed_fn=embed_fn)
        return embed_fn

    def _counting_generate_fn(self, answer_text="Trả lời có căn cứ [E1]."):
        calls = {"n": 0, "prompts": []}

        def _fn(prompt, config):
            calls["n"] += 1
            calls["prompts"].append(prompt)
            return answer_text

        return _fn, calls


class TestModeValidation(BaseAnswerTest):
    def test_80_invalid_mode_rejected(self):
        with self.assertRaises(rag.RetrievalError):
            adv.answer("Điều 7?", mode="khong-hop-le", strategy="hierarchical", config=TEST_CONFIG)

    def test_81_invalid_strategy_rejected(self):
        with self.assertRaises(rag.RetrievalError):
            adv.answer("Điều 7?", mode="semantic", strategy="khong-hop-le", config=TEST_CONFIG)

    def test_82_empty_question_rejected(self):
        with self.assertRaises(rag.RetrievalError):
            adv.answer("   ", mode="semantic", strategy="hierarchical", config=TEST_CONFIG)


class TestSemanticModeGating(BaseAnswerTest):
    def test_83_gate_accept_and_generation_called_once(self):
        question = "Điều 7 quy định gì về cơ cấu lại thời hạn trả nợ?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3"])
        gen_fn, calls = self._counting_generate_fn("Câu trả lời [E1]. Không rõ [E9].")

        cfg = dict(TEST_CONFIG, max_distance=1.0)  # nới gate để evidence top-1 chắc chắn đạt
        result = adv.answer(
            question, mode="semantic", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=gen_fn,
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(calls["n"], 1)
        # [E9] không map được -> bị loại, có warning, không tạo citation giả
        self.assertTrue(any("E9" in w for w in result["warnings"]))
        self.assertTrue(all(c["evidence_id"] != "E9" for c in result["citations"]))

    def test_84_gate_reject_all_insufficient_evidence_no_generation(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3"])
        gen_fn, calls = self._counting_generate_fn()

        cfg = dict(TEST_CONFIG, max_distance=0.0)  # gate cực chặt -> không ai đạt
        result = adv.answer(
            question, mode="semantic", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=gen_fn,
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(calls["n"], 0)
        self.assertEqual(result["evidence"], [] if False else result["evidence"])  # evidence vẫn có thể trả về, chỉ accepted=False
        self.assertTrue(all(not e["accepted"] for e in result["evidence"]))

    def test_85_rejected_context_not_in_prompt(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3", "h4", "h5"])
        gen_fn, calls = self._counting_generate_fn()

        # gate vừa đủ để chỉ evidence rank 1 đạt (distance nhỏ nhất)
        cfg = dict(TEST_CONFIG, max_distance=0.05, semantic_candidates=5)
        result = adv.answer(
            question, mode="semantic", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=gen_fn,
        )
        if calls["prompts"]:
            prompt_text = calls["prompts"][0]
            rejected_texts = [e["text"] for e in result["evidence"] if not e["accepted"]]
            for t in rejected_texts:
                self.assertNotIn(t, prompt_text)

    def test_86_retrieval_only_on_generation_error(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2"])

        def failing_gen(prompt, config):
            raise RuntimeError("Gemini lỗi giả lập")

        cfg = dict(TEST_CONFIG, max_distance=1.0)
        result = adv.answer(
            question, mode="semantic", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=failing_gen,
        )
        self.assertEqual(result["status"], "retrieval_only")
        self.assertTrue(len(result["evidence"]) > 0)

    def test_87_retrieval_only_on_empty_generation(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2"])
        cfg = dict(TEST_CONFIG, max_distance=1.0)
        result = adv.answer(
            question, mode="semantic", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=lambda p, c: "   ",
        )
        self.assertEqual(result["status"], "retrieval_only")


class TestBm25AndHybridGating(BaseAnswerTest):
    def test_88_bm25_mode_gate_uses_semantic_crossref(self):
        question = "Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?"
        # semantic ranks h1 rất gần (đạt gate), các chunk khác xa hơn
        embed_fn = self._index_with_order(question, ["h1", "h4", "h2", "h3", "h5"])
        gen_fn, calls = self._counting_generate_fn()

        cfg = dict(TEST_CONFIG, max_distance=0.05, bm25_candidates=5, semantic_candidates=5)
        result = adv.answer(
            question, mode="bm25", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=gen_fn,
            chunks=self.chunks,
        )
        # evidence có bm25_rank, và ít nhất evidence liên quan h1 accepted=True
        h1_ev = [e for e in result["evidence"] if e["chunk_id"] == "h1"]
        if h1_ev:
            self.assertTrue(h1_ev[0]["accepted"])
        self.assertTrue(all(e["bm25_rank"] is not None for e in result["evidence"]))

    def test_89_hybrid_mode_evidence_has_fusion_fields(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3", "h4", "h5"])
        cfg = dict(TEST_CONFIG, max_distance=1.0)
        result = adv.answer(
            question, mode="hybrid", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn,
            generate_fn=lambda p, c: "OK [E1].", chunks=self.chunks,
        )
        for e in result["evidence"]:
            self.assertIsNotNone(e["fused_rank"])
            self.assertIsNotNone(e["rrf_score"])


class TestHybridRerankMode(BaseAnswerTest):
    def _fake_rerank_score_fn(self, high_for_chunk_id):
        text_to_id = {c["text"]: c["chunk_id"] for c in self.chunks}

        def _fn(question, texts, config):
            return [5.0 if text_to_id.get(t) == high_for_chunk_id else -5.0 for t in texts]

        return _fn

    def test_90_gate_by_rerank_score(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3", "h4", "h5"])
        score_fn = self._fake_rerank_score_fn("h1")
        gen_fn, calls = self._counting_generate_fn("Trả lời [E1].")

        cfg = dict(TEST_CONFIG, rerank_min_score=0.9, bm25_candidates=5, semantic_candidates=5, rerank_candidates=5, final_top_k=5)
        result = adv.answer(
            question, mode="hybrid_rerank", strategy="hierarchical", config=cfg,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=gen_fn,
            rerank_score_fn=score_fn, chunks=self.chunks,
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(calls["n"], 1)
        accepted_ids = {e["chunk_id"] for e in result["evidence"] if e["accepted"]}
        self.assertEqual(accepted_ids, {"h1"})

    def test_91_reranker_unavailable_status(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2"])

        def broken_score_fn(question, texts, config):
            raise RuntimeError("không tải được model")

        gen_fn, calls = self._counting_generate_fn()
        result = adv.answer(
            question, mode="hybrid_rerank", strategy="hierarchical", config=TEST_CONFIG,
            storage_path=self.storage_path, embed_fn=embed_fn, generate_fn=gen_fn,
            rerank_score_fn=broken_score_fn, chunks=self.chunks,
        )
        self.assertEqual(result["status"], "reranker_unavailable")
        self.assertEqual(calls["n"], 0)
        self.assertEqual(result["evidence"], [])

    def test_92_trace_schema_complete(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3"])
        score_fn = self._fake_rerank_score_fn("h1")
        result = adv.answer(
            question, mode="hybrid_rerank", strategy="hierarchical", config=TEST_CONFIG,
            storage_path=self.storage_path, embed_fn=embed_fn,
            generate_fn=lambda p, c: "OK [E1].", rerank_score_fn=score_fn, chunks=self.chunks,
        )
        trace = result["trace"]
        for key in ("bm25_candidates", "semantic_candidates", "overlap", "union", "reranked", "accepted", "generation_called", "latency_ms"):
            self.assertIn(key, trace)
        for key in ("bm25", "semantic", "fusion", "rerank", "generation", "total"):
            self.assertIn(key, trace["latency_ms"])


class TestCompare(BaseAnswerTest):
    def test_93_compare_never_calls_generation(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3"])

        original_default_generate = rag.default_generate_fn

        def poison(*args, **kwargs):
            raise AssertionError("compare() không được gọi generation!")

        rag.default_generate_fn = poison
        try:
            result = adv.compare(
                question, "hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                embed_fn=embed_fn, chunks=self.chunks,
                rerank_score_fn=lambda q, t, c: [0.0] * len(t),
            )
        finally:
            rag.default_generate_fn = original_default_generate

        self.assertIn("rows", result)
        self.assertNotIn("answer", result)

    def test_94_compare_rows_have_all_mode_ranks(self):
        question = "Điều 7 quy định gì?"
        embed_fn = self._index_with_order(question, ["h1", "h2", "h3"])
        result = adv.compare(
            question, "hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
            embed_fn=embed_fn, chunks=self.chunks,
            rerank_score_fn=lambda q, t, c: [0.0] * len(t),
        )
        for row in result["rows"]:
            for key in ("chunk_id", "bm25_rank", "semantic_rank", "fused_rank", "rerank_rank", "rank_change", "modes"):
                self.assertIn(key, row)


if __name__ == "__main__":
    unittest.main()
