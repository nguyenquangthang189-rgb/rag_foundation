"""
Test evaluate.py (Buổi 09): metrics thuần (hand-calculated), derive parent
relevance từ child gold label, _ranked_ids_for_mode() 4 mode, evaluate() end-
to-end, save_report(). Không gọi Chroma/Gemini/reranker thật.
"""

import json
import tempfile
import unittest
from pathlib import Path

from _common import TEST_CONFIG, load_fixture_chunks, hash_embed_fn, index_chunks_into_chroma, build_hier_store, fixed_query_generator_fn  # noqa: E402
import evaluate as ev  # noqa: E402
import hierarchical_rag as hier  # noqa: E402


class TestMetricsFormulas(unittest.TestCase):
    def test_01_recall_at_k(self):
        self.assertEqual(ev.recall_at_k(["a", "b", "c"], ["b", "z"], 3), 0.5)
        self.assertIsNone(ev.recall_at_k(["a"], [], 3))

    def test_02_mrr_at_k(self):
        self.assertAlmostEqual(ev.mrr_at_k(["a", "b", "c"], ["c"], 3), 1 / 3)
        self.assertEqual(ev.mrr_at_k(["a", "b"], ["z"], 2), 0.0)

    def test_03_ndcg_at_k_perfect_order(self):
        self.assertAlmostEqual(ev.ndcg_at_k(["a", "b"], ["a", "b"], 2), 1.0, places=9)

    def test_04_ndcg_at_k_worse_order_lower_score(self):
        perfect = ev.ndcg_at_k(["a", "b"], ["a", "b"], 2)
        worse = ev.ndcg_at_k(["b", "a"], ["a"], 2)
        self.assertLess(worse, perfect)


class TestDeriveParentRelevance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "S", "page_start": 1, "page_end": 1, "text": "Điều 5. Khoản 1. Nội dung."},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "S", "page_start": 1, "page_end": 1, "text": "Điều 5. Khoản 2. Nội dung."},
            {"chunk_id": "c3", "strategy": "hierarchical", "source": "S", "page_start": 1, "page_end": 1, "text": "Điều 9. Khoản 1. Nội dung khác."},
        ]
        config = dict(TEST_CONFIG, parent_max_chars=500)
        self.store = build_hier_store(self.tmp.name, self.chunks, config)

    def tearDown(self):
        self.tmp.cleanup()

    def test_10_maps_children_to_same_parent(self):
        parent_ids = ev.derive_relevant_parent_ids(["c1", "c2"], self.store)
        self.assertEqual(len(parent_ids), 1)  # c1,c2 cùng article 5 -> cùng 1 parent

    def test_11_different_article_different_parent(self):
        parent_ids = ev.derive_relevant_parent_ids(["c1", "c3"], self.store)
        self.assertEqual(len(parent_ids), 2)

    def test_12_unknown_chunk_id_ignored_not_raise(self):
        parent_ids = ev.derive_relevant_parent_ids(["c1", "does-not-exist"], self.store)
        self.assertEqual(len(parent_ids), 1)

    def test_13_empty_input(self):
        self.assertEqual(ev.derive_relevant_parent_ids([], self.store), [])


class TestRankedIdsForMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = str(Path(self.tmp.name) / "chroma")
        self.chunks = load_fixture_chunks("hierarchical")
        self.config = dict(
            TEST_CONFIG,
            multi_query_count=1, multi_query_max_chars=300, multi_query_temperature=0.0,
            multi_query_original_weight=1.0, multi_query_variant_weight=1.0, multi_query_rrf_k=60,
            per_query_candidates=10, parent_max_chars=2000, parent_score_child_limit=5,
            parent_rrf_k=60, parent_candidates=10, final_parent_top_k=3, total_context_max_chars=5000,
            bm25_candidates=20, semantic_candidates=20, rrf_k=60, rerank_candidates=20, final_top_k=3,
        )
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", self.config, embed_fn=hash_embed_fn)
        self.store = build_hier_store(Path(self.tmp.name) / "hierarchy", self.chunks, self.config)
        self.variant_gen = fixed_query_generator_fn([{"text": "Nội dung Điều 7 là gì?", "focus": "paraphrase"}])

    def tearDown(self):
        self.tmp.cleanup()

    def _score_fn(self, question, texts, config):
        return [1.0] * len(texts)

    def test_20_child_modes_return_chunk_ids(self):
        for mode in ("single_flat", "multi_flat"):
            ranked = ev._ranked_ids_for_mode(
                mode, "Điều 7 quy định gì?", "hierarchical", self.config, self.chunks,
                store=self.store, storage_path=self.storage_path, embed_fn=hash_embed_fn,
                query_generator_fn=self.variant_gen, rerank_score_fn=self._score_fn, query_cache={},
            )
            self.assertTrue(all(cid.startswith("h") for cid in ranked))

    def test_21_parent_modes_return_parent_ids(self):
        for mode in ("single_parent", "multi_parent"):
            ranked = ev._ranked_ids_for_mode(
                mode, "Điều 7 quy định gì?", "hierarchical", self.config, self.chunks,
                store=self.store, storage_path=self.storage_path, embed_fn=hash_embed_fn,
                query_generator_fn=self.variant_gen, rerank_score_fn=self._score_fn, query_cache={},
            )
            self.assertTrue(len(ranked) >= 1)
            all_parent_ids = set(self.store["parents_by_id"].keys())
            self.assertTrue(set(ranked) <= all_parent_ids)

    def test_22_parent_mode_without_store_raises(self):
        with self.assertRaises(RuntimeError):
            ev._ranked_ids_for_mode(
                "single_parent", "Điều 7 quy định gì?", "hierarchical", self.config, self.chunks,
                store=None, storage_path=self.storage_path, embed_fn=hash_embed_fn,
                rerank_score_fn=self._score_fn, query_cache={},
            )

    def test_23_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            ev._ranked_ids_for_mode(
                "bad_mode", "Điều 7 quy định gì?", "hierarchical", self.config, self.chunks,
                store=self.store, storage_path=self.storage_path, embed_fn=hash_embed_fn,
                rerank_score_fn=self._score_fn, query_cache={},
            )


class TestEvaluateEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = str(Path(self.tmp.name) / "chroma")
        self.chunks = load_fixture_chunks("hierarchical")
        self.config = dict(
            TEST_CONFIG,
            multi_query_count=1, multi_query_max_chars=300, multi_query_temperature=0.0,
            multi_query_original_weight=1.0, multi_query_variant_weight=1.0, multi_query_rrf_k=60,
            per_query_candidates=10, parent_max_chars=2000, parent_score_child_limit=5,
            parent_rrf_k=60, parent_candidates=10, final_parent_top_k=3, total_context_max_chars=5000,
            bm25_candidates=20, semantic_candidates=20, rrf_k=60, rerank_candidates=20, final_top_k=3,
        )
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", self.config, embed_fn=hash_embed_fn)
        self.hier_dir = Path(self.tmp.name) / "hierarchy"
        build_hier_store(self.hier_dir, self.chunks, self.config)
        self.variant_gen = fixed_query_generator_fn([{"text": "Nội dung Điều 7 là gì?", "focus": "paraphrase"}])
        self.questions = [
            {"query_id": "Q01", "question": "Điều 7 quy định gì?", "relevant_chunk_ids": ["h1", "h2"], "scope": "hierarchical"},
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def _score_fn(self, question, texts, config):
        return [1.0] * len(texts)

    def test_30_evaluate_all_four_modes(self):
        report = ev.evaluate(
            self.questions, list(hier.VALID_MODES), "hierarchical", 3, config=self.config,
            storage_path=self.storage_path, hierarchy_dir=self.hier_dir, embed_fn=hash_embed_fn,
            query_generator_fn=self.variant_gen, rerank_score_fn=self._score_fn, chunks=self.chunks,
        )
        self.assertEqual(set(report["results"].keys()), set(hier.VALID_MODES))
        for mode, res in report["results"].items():
            self.assertEqual(res["n_failures"], 0)
            self.assertIsNotNone(res["recall_at_k"])
        self.assertEqual(report["results"]["single_flat"]["unit_type"], "child")
        self.assertEqual(report["results"]["single_parent"]["unit_type"], "parent")

    def test_31_needs_human_review_warning_propagated(self):
        questions = [dict(self.questions[0], needs_human_review=True)]
        report = ev.evaluate(
            questions, ["single_flat"], "hierarchical", 3, config=self.config,
            storage_path=self.storage_path, hierarchy_dir=self.hier_dir, embed_fn=hash_embed_fn,
            query_generator_fn=self.variant_gen, rerank_score_fn=self._score_fn, chunks=self.chunks,
        )
        self.assertTrue(report["needs_human_review_warning"])

    def test_32_save_report_writes_json_file(self):
        report = ev.evaluate(
            self.questions, ["single_flat"], "hierarchical", 3, config=self.config,
            storage_path=self.storage_path, hierarchy_dir=self.hier_dir, embed_fn=hash_embed_fn,
            query_generator_fn=self.variant_gen, rerank_score_fn=self._score_fn, chunks=self.chunks,
        )
        reports_dir = Path(self.tmp.name) / "reports"
        path = ev.save_report(report, reports_dir=reports_dir)
        self.assertTrue(path.exists())
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        self.assertEqual(loaded["strategy"], "hierarchical")


class TestLoadQuestions(unittest.TestCase):
    def test_40_missing_required_field_raises(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / "q.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump([{"query_id": "Q1", "question": "x?"}], f)  # thiếu relevant_chunk_ids/scope
            with self.assertRaises(ValueError):
                ev.load_questions(path)

    def test_41_empty_list_raises(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / "q.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump([], f)
            with self.assertRaises(ValueError):
                ev.load_questions(path)


if __name__ == "__main__":
    unittest.main()
