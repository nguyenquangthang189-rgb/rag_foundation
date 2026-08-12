"""
Test cross-encoder reranker (Buổi 08) — hoàn toàn offline bằng score_fn
injectable. KHÔNG tải model thật, KHÔNG dùng mạng.
"""

import math
import unittest

from _common import TEST_CONFIG  # noqa: E402
import advanced_rag as adv  # noqa: E402
import rag  # noqa: E402


def _fused_row(cid, fused_rank, text=None):
    return {
        "chunk_id": cid, "text": text or f"text-{cid}", "source": "S",
        "page_start": 1, "page_end": 1,
        "bm25_rank": fused_rank, "bm25_score": 1.0,
        "semantic_rank": fused_rank, "semantic_distance": 0.1,
        "rrf_score": 1.0 / fused_rank, "fused_rank": fused_rank,
        "matched_by": ["bm25", "semantic"],
    }


class TestReranker(unittest.TestCase):
    def setUp(self):
        self.config = dict(TEST_CONFIG, rerank_candidates=3, final_top_k=2)

    def test_50_lazy_loading_no_model_touched_without_call(self):
        self.assertEqual(adv._RERANKER_CACHE, {})
        # chỉ import module không được kích hoạt load model
        import advanced_rag  # noqa: F401
        self.assertEqual(adv._RERANKER_CACHE, {})

    def test_51_one_pair_per_candidate(self):
        fused = [_fused_row("A", 1), _fused_row("B", 2), _fused_row("C", 3)]
        seen_calls = []

        def score_fn(question, texts, config):
            seen_calls.append(list(texts))
            return [0.0] * len(texts)

        adv.rerank("câu hỏi?", fused, self.config, score_fn=score_fn)
        self.assertEqual(len(seen_calls), 1)
        self.assertEqual(seen_calls[0], ["text-A", "text-B", "text-C"])

    def test_52_batch_does_not_change_count(self):
        fused = [_fused_row(str(i), i) for i in range(1, 4)]
        cfg = dict(self.config, rerank_candidates=3, final_top_k=3, rerank_batch_size=1)

        def score_fn(question, texts, config):
            return [float(i) for i in range(len(texts))]

        result = adv.rerank("câu hỏi?", fused, cfg, score_fn=score_fn)
        self.assertEqual(len(result), 3)

    def test_53_sigmoid_score_correct(self):
        fused = [_fused_row("A", 1)]
        cfg = dict(self.config, rerank_candidates=1, final_top_k=1)

        def score_fn(question, texts, config):
            return [2.0]

        result = adv.rerank("câu hỏi?", fused, cfg, score_fn=score_fn)
        expected = 1.0 / (1.0 + math.exp(-2.0))
        self.assertAlmostEqual(result[0]["rerank_score"], expected, places=10)
        self.assertEqual(result[0]["rerank_raw_score"], 2.0)

    def test_54_sort_by_score_then_fused_rank_then_id(self):
        fused = [_fused_row("A", 1), _fused_row("B", 2), _fused_row("C", 3)]
        cfg = dict(self.config, rerank_candidates=3, final_top_k=3)

        def score_fn(question, texts, config):
            # C điểm cao nhất, A và B bằng nhau -> tie-break theo fused_rank
            mapping = {"text-A": 0.0, "text-B": 0.0, "text-C": 5.0}
            return [mapping[t] for t in texts]

        result = adv.rerank("câu hỏi?", fused, cfg, score_fn=score_fn)
        self.assertEqual([r["chunk_id"] for r in result], ["C", "A", "B"])

    def test_55_rank_change_correct(self):
        fused = [_fused_row("A", 1), _fused_row("B", 2)]
        cfg = dict(self.config, rerank_candidates=2, final_top_k=2)

        def score_fn(question, texts, config):
            # đảo ngược thứ hạng: B lên đầu
            mapping = {"text-A": 0.0, "text-B": 5.0}
            return [mapping[t] for t in texts]

        result = adv.rerank("câu hỏi?", fused, cfg, score_fn=score_fn)
        by_id = {r["chunk_id"]: r for r in result}
        self.assertEqual(by_id["B"]["rerank_rank"], 1)
        self.assertEqual(by_id["B"]["rank_change"], 2 - 1)  # fused_rank(2) - rerank_rank(1)
        self.assertEqual(by_id["A"]["rerank_rank"], 2)
        self.assertEqual(by_id["A"]["rank_change"], 1 - 2)

    def test_56_only_rerank_candidates_limit(self):
        fused = [_fused_row(str(i), i) for i in range(1, 6)]  # 5 candidate
        cfg = dict(self.config, rerank_candidates=3, final_top_k=3)
        seen = {}

        def score_fn(question, texts, config):
            seen["n"] = len(texts)
            return [0.0] * len(texts)

        adv.rerank("câu hỏi?", fused, cfg, score_fn=score_fn)
        self.assertEqual(seen["n"], 3)

    def test_57_final_top_k_limit(self):
        fused = [_fused_row(str(i), i) for i in range(1, 4)]
        cfg = dict(self.config, rerank_candidates=3, final_top_k=1)

        def score_fn(question, texts, config):
            return [0.0] * len(texts)

        result = adv.rerank("câu hỏi?", fused, cfg, score_fn=score_fn)
        self.assertEqual(len(result), 1)

    def test_58_model_error_not_silent_fallback(self):
        fused = [_fused_row("A", 1)]

        def score_fn(question, texts, config):
            raise RuntimeError("model tải lỗi giả lập")

        with self.assertRaises(adv.RerankerUnavailableError):
            adv.rerank("câu hỏi?", fused, self.config, score_fn=score_fn)

    def test_59_no_real_model_or_network_used(self):
        # Đảm bảo score_fn injectable hoàn toàn thay thế _default_rerank_score_fn
        # -> transformers/torch không bị import trong test.
        import sys

        fused = [_fused_row("A", 1)]
        adv.rerank("câu hỏi?", fused, self.config, score_fn=lambda q, t, c: [0.0] * len(t))
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_60_empty_fused_list_returns_empty(self):
        result = adv.rerank("câu hỏi?", [], self.config, score_fn=lambda q, t, c: [])
        self.assertEqual(result, [])

    def test_61_empty_question_fails(self):
        with self.assertRaises(rag.RetrievalError):
            adv.rerank("  ", [_fused_row("A", 1)], self.config, score_fn=lambda q, t, c: [0.0])


if __name__ == "__main__":
    unittest.main()
