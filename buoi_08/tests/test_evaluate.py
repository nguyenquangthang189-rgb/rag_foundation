"""
Test evaluate.py — Recall@K, MRR@K, nDCG@K với ranking nhỏ tính tay được.

Không gọi generation, không Internet, không model thật.
"""

import tempfile
import unittest

from _common import BASE_DIR, TEST_CONFIG, load_fixture_chunks, doc_key, query_key, make_lookup_embed_fn, index_chunks_into_chroma  # noqa: E402
import evaluate as ev  # noqa: E402
import advanced_rag as adv  # noqa: E402


class TestMetricsHandCalculated(unittest.TestCase):
    def test_100_recall_at_k(self):
        ranked = ["A", "B", "C", "D"]
        # relevant = {B, D}, k=2 -> top2 = [A,B] -> hit 1/2 = 0.5
        self.assertAlmostEqual(ev.recall_at_k(ranked, ["B", "D"], 2), 0.5)
        # k=4 -> hit 2/2 = 1.0
        self.assertAlmostEqual(ev.recall_at_k(ranked, ["B", "D"], 4), 1.0)
        # không có relevant -> None
        self.assertIsNone(ev.recall_at_k(ranked, [], 3))

    def test_101_mrr_at_k(self):
        ranked = ["A", "B", "C"]
        # relevant đầu tiên ở vị trí 2 -> 1/2
        self.assertAlmostEqual(ev.mrr_at_k(ranked, ["B"], 3), 0.5)
        # relevant ở vị trí 1 -> 1.0
        self.assertAlmostEqual(ev.mrr_at_k(ranked, ["A"], 3), 1.0)
        # relevant ngoài top-k -> 0.0
        self.assertAlmostEqual(ev.mrr_at_k(ranked, ["C"], 1), 0.0)
        self.assertIsNone(ev.mrr_at_k(ranked, [], 3))

    def test_102_ndcg_at_k_perfect_ranking(self):
        ranked = ["A", "B"]
        # cả 2 đều relevant, đúng thứ tự lý tưởng -> nDCG = 1.0
        self.assertAlmostEqual(ev.ndcg_at_k(ranked, ["A", "B"], 2), 1.0, places=10)

    def test_103_ndcg_at_k_hand_calculated(self):
        import math

        ranked = ["A", "B", "C"]
        relevant = ["B"]  # chỉ B relevant, ở vị trí 2
        # DCG = 1/log2(2+1) = 1/log2(3)
        # IDCG (1 relevant, đặt ở vị trí 1 lý tưởng) = 1/log2(1+1) = 1/log2(2) = 1
        expected_dcg = 1.0 / math.log2(3)
        expected_ndcg = expected_dcg / 1.0
        self.assertAlmostEqual(ev.ndcg_at_k(ranked, relevant, 3), expected_ndcg, places=10)

    def test_104_ndcg_no_relevant_found(self):
        ranked = ["A", "B", "C"]
        self.assertAlmostEqual(ev.ndcg_at_k(ranked, ["Z"], 3), 0.0)

    def test_105_ndcg_empty_relevant_is_none(self):
        self.assertIsNone(ev.ndcg_at_k(["A"], [], 3))


class TestLoadQuestions(unittest.TestCase):
    def test_106_missing_field_raises(self):
        import tempfile as tf
        import json
        import os

        with tf.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump([{"query_id": "Q1", "question": "abc"}], f)  # thiếu relevant_chunk_ids, scope
            path = f.name
        try:
            with self.assertRaises(ValueError):
                ev.load_questions(path)
        finally:
            os.unlink(path)

    def test_107_valid_questions_load(self):
        questions = ev.load_questions(BASE_DIR / "eval" / "questions.json")
        self.assertGreaterEqual(len(questions), 8)
        for q in questions:
            self.assertIn("query_id", q)


class TestEvaluateIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = self.tmp.name
        self.chunks = load_fixture_chunks("hierarchical")

    def tearDown(self):
        self.tmp.cleanup()

    def test_108_evaluate_uses_same_corpus_and_k_for_all_modes(self):
        questions = [
            {"query_id": "Q1", "question": "Điều 7 quy định gì?", "relevant_chunk_ids": ["h1"], "scope": "in_scope", "needs_human_review": True},
        ]
        dim = TEST_CONFIG["embedding_dim"]
        mapping = {}
        for i, c in enumerate(self.chunks):
            vec = [0.0] * dim
            vec[0] = 1.0 - i * 0.1
            mapping[doc_key(c["source"], c["text"])] = vec
        q_vec = [0.0] * dim
        q_vec[0] = 1.0
        mapping[query_key("Điều 7 quy định gì?")] = q_vec
        embed_fn = make_lookup_embed_fn(mapping)
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)

        report = ev.evaluate(
            questions, ["bm25", "semantic", "hybrid"], "hierarchical", 3,
            config=TEST_CONFIG, storage_path=self.storage_path, embed_fn=embed_fn, chunks=self.chunks,
        )
        self.assertEqual(report["k"], 3)
        self.assertEqual(set(report["results"].keys()), {"bm25", "semantic", "hybrid"})
        for mode, res in report["results"].items():
            self.assertEqual(res["n_questions_run"], 1)

    def test_109_needs_review_warning_propagated(self):
        questions = [{"query_id": "Q1", "question": "abc", "relevant_chunk_ids": [], "scope": "out_of_scope", "needs_human_review": True}]
        report = ev.evaluate(
            questions, ["bm25"], "hierarchical", 3,
            config=TEST_CONFIG, storage_path=self.storage_path, chunks=self.chunks,
        )
        self.assertTrue(report["needs_human_review_warning"])

    def test_110_no_generation_called_during_evaluate(self):
        import rag

        original = rag.default_generate_fn

        def poison(*a, **k):
            raise AssertionError("evaluate() không được gọi generation!")

        rag.default_generate_fn = poison
        try:
            questions = [{"query_id": "Q1", "question": "Điều 7?", "relevant_chunk_ids": ["h1"], "scope": "in_scope", "needs_human_review": True}]
            ev.evaluate(questions, ["bm25"], "hierarchical", 3, config=TEST_CONFIG, storage_path=self.storage_path, chunks=self.chunks)
        finally:
            rag.default_generate_fn = original

    def test_111_query_failure_recorded_not_silently_dropped(self):
        questions = [{"query_id": "QBAD", "question": "", "relevant_chunk_ids": ["h1"], "scope": "in_scope", "needs_human_review": True}]
        report = ev.evaluate(
            questions, ["bm25"], "hierarchical", 3,
            config=TEST_CONFIG, storage_path=self.storage_path, chunks=self.chunks,
        )
        self.assertEqual(report["results"]["bm25"]["n_failures"], 1)
        self.assertEqual(report["results"]["bm25"]["failures"][0]["query_id"], "QBAD")


if __name__ == "__main__":
    unittest.main()
