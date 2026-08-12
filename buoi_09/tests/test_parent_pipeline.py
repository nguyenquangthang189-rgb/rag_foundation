"""
Test child->parent mapping, parent aggregation, context budget, parent rerank
(Buổi 09). Không gọi Chroma/Gemini/reranker thật.
"""

import math
import tempfile
import unittest
from pathlib import Path

from _common import TEST_CONFIG, build_hier_store  # noqa: E402
import hierarchical_rag as hier  # noqa: E402


def _mk(cid, source, text):
    return {"chunk_id": cid, "strategy": "hierarchical", "source": source, "page_start": 1, "page_end": 1, "text": text}


class ParentPipelineTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        # article 5 (S1): c1, c2 ; article 6 (S1): c3, c4 ; source S2 fallback: c5
        self.chunks = [
            _mk("c1", "S1", "Điều 5. Khoản 1. Nội dung một."),
            _mk("c2", "S1", "Điều 5. Khoản 2. Nội dung hai."),
            _mk("c3", "S1", "Điều 6. Khoản 1. Nội dung ba."),
            _mk("c4", "S1", "Điều 6. Khoản 2. Nội dung bốn."),
            _mk("c5", "S2", "Nội dung không có tiêu đề, đứng một mình."),
        ]
        self.config = dict(TEST_CONFIG, parent_max_chars=500, parent_score_child_limit=3, parent_rrf_k=60)
        self.store = build_hier_store(self.tmp.name, self.chunks, self.config)
        self.parent_A = self.store["children_by_id"]["c1"]["parent_id"]  # article 5
        self.parent_B = self.store["children_by_id"]["c3"]["parent_id"]  # article 6
        self.parent_C = self.store["children_by_id"]["c5"]["parent_id"]  # S2 fallback

    def tearDown(self):
        self.tmp.cleanup()

    def _fused(self, ordered_child_ids):
        """Giả lập output cross_query_rrf(): rank 1..n theo thứ tự đưa vào."""
        return [
            {
                "child_id": cid, "text": f"text-{cid}", "source": "x",
                "page_start": 1, "page_end": 1,
                "multi_query_rank": i,
                "support_query_ids": ["Q0"],
                "support_query_count": 1,
            }
            for i, cid in enumerate(ordered_child_ids, start=1)
        ]


class TestMapChildrenToParents(ParentPipelineTestBase):
    def test_01_maps_correct_parent_id(self):
        fused = self._fused(["c1", "c3", "c5"])
        mapped = hier.map_children_to_parents(fused, self.store)
        by_id = {m["child_id"]: m for m in mapped}
        self.assertEqual(by_id["c1"]["parent_id"], self.parent_A)
        self.assertEqual(by_id["c3"]["parent_id"], self.parent_B)
        self.assertEqual(by_id["c5"]["parent_id"], self.parent_C)

    def test_02_preserves_original_fused_fields(self):
        fused = self._fused(["c1"])
        mapped = hier.map_children_to_parents(fused, self.store)
        self.assertEqual(mapped[0]["multi_query_rank"], 1)
        self.assertIn("child_ambiguous", mapped[0])

    def test_03_unknown_child_id_raises(self):
        fused = self._fused(["c1"])
        fused[0]["child_id"] = "does-not-exist"
        with self.assertRaises(hier.HierarchyError):
            hier.map_children_to_parents(fused, self.store)


class TestAggregateParents(ParentPipelineTestBase):
    def test_10_parent_rrf_score_hand_calculated(self):
        # rank: c1=1, c3=2, c5=3, c2=4, c4=5
        fused = self._fused(["c1", "c3", "c5", "c2", "c4"])
        mapped = hier.map_children_to_parents(fused, self.store)
        limited, all_candidates = hier.aggregate_parents(mapped, self.store, self.config)
        by_id = {p["parent_id"]: p for p in all_candidates}

        rrf_k = self.config["parent_rrf_k"]
        expected_A = 1.0 / (rrf_k + 1) + 1.0 / (rrf_k + 4)  # c1(rank1) + c2(rank4)
        expected_B = 1.0 / (rrf_k + 2) + 1.0 / (rrf_k + 5)  # c3(rank2) + c4(rank5)
        expected_C = 1.0 / (rrf_k + 3)  # c5(rank3) only

        self.assertAlmostEqual(by_id[self.parent_A]["parent_rrf_score"], expected_A, places=9)
        self.assertAlmostEqual(by_id[self.parent_B]["parent_rrf_score"], expected_B, places=9)
        self.assertAlmostEqual(by_id[self.parent_C]["parent_rrf_score"], expected_C, places=9)

    def test_11_ranking_order(self):
        fused = self._fused(["c1", "c3", "c5", "c2", "c4"])
        mapped = hier.map_children_to_parents(fused, self.store)
        limited, all_candidates = hier.aggregate_parents(mapped, self.store, self.config)
        self.assertEqual([p["parent_id"] for p in all_candidates], [self.parent_A, self.parent_B, self.parent_C])
        self.assertEqual([p["parent_rank"] for p in all_candidates], [1, 2, 3])

    def test_12_anchor_and_supporting_vs_scoring_child_ids(self):
        fused = self._fused(["c1", "c3", "c5", "c2", "c4"])
        mapped = hier.map_children_to_parents(fused, self.store)
        limited, all_candidates = hier.aggregate_parents(mapped, self.store, self.config)
        by_id = {p["parent_id"]: p for p in all_candidates}
        pa = by_id[self.parent_A]
        self.assertEqual(pa["anchor_child_id"], "c1")
        self.assertEqual(sorted(pa["supporting_child_ids"]), ["c1", "c2"])
        self.assertEqual(sorted(pa["scoring_child_ids"]), ["c1", "c2"])

    def test_13_score_child_limit_restricts_scoring_not_supporting(self):
        config = dict(self.config, parent_score_child_limit=1)
        fused = self._fused(["c1", "c3", "c5", "c2", "c4"])
        mapped = hier.map_children_to_parents(fused, self.store)
        limited, all_candidates = hier.aggregate_parents(mapped, self.store, config)
        by_id = {p["parent_id"]: p for p in all_candidates}
        pa = by_id[self.parent_A]
        self.assertEqual(pa["scoring_child_ids"], ["c1"])  # chỉ top-1 theo rank
        self.assertEqual(sorted(pa["supporting_child_ids"]), ["c1", "c2"])  # vẫn đủ cả 2
        rrf_k = config["parent_rrf_k"]
        self.assertAlmostEqual(pa["parent_rrf_score"], 1.0 / (rrf_k + 1), places=9)

    def test_14_parent_candidates_limited_by_parent_candidates_config(self):
        config = dict(self.config, parent_candidates=2)
        fused = self._fused(["c1", "c3", "c5", "c2", "c4"])
        mapped = hier.map_children_to_parents(fused, self.store)
        limited, all_candidates = hier.aggregate_parents(mapped, self.store, config)
        self.assertEqual(len(all_candidates), 3)
        self.assertEqual(len(limited), 2)

    def test_15_parent_text_and_structural_path_from_store(self):
        fused = self._fused(["c1", "c2"])
        mapped = hier.map_children_to_parents(fused, self.store)
        limited, all_candidates = hier.aggregate_parents(mapped, self.store, self.config)
        pa = all_candidates[0]
        self.assertIn("Nội dung một.", pa["text"])
        self.assertIn("Nội dung hai.", pa["text"])
        self.assertEqual(pa["structural_path"]["article"], "5")


class TestApplyContextBudget(unittest.TestCase):
    def _p(self, pid, char_count):
        return {"parent_id": pid, "char_count": char_count, "text": "x" * char_count}

    def test_20_greedy_inclusion_within_budget(self):
        config = dict(TEST_CONFIG, total_context_max_chars=1000)
        candidates = [self._p("p1", 300), self._p("p2", 300), self._p("p3", 300), self._p("p4", 300)]
        selected, total, warning = hier.apply_context_budget(candidates, config)
        self.assertEqual([p["parent_id"] for p in selected], ["p1", "p2", "p3"])
        self.assertEqual(total, 900)
        self.assertIsNone(warning)

    def test_21_first_parent_always_included_even_if_oversized(self):
        config = dict(TEST_CONFIG, total_context_max_chars=100)
        candidates = [self._p("p1", 500), self._p("p2", 50)]
        selected, total, warning = hier.apply_context_budget(candidates, config)
        self.assertEqual([p["parent_id"] for p in selected], ["p1"])
        self.assertIsNotNone(warning)

    def test_22_empty_candidates(self):
        config = dict(TEST_CONFIG, total_context_max_chars=1000)
        selected, total, warning = hier.apply_context_budget([], config)
        self.assertEqual(selected, [])
        self.assertEqual(total, 0)


class TestRerankParents(unittest.TestCase):
    def _p(self, pid, text, rank):
        return {
            "parent_id": pid, "text": text, "source": "S", "page_start": 1, "page_end": 1,
            "structural_path": {}, "anchor_child_id": "c1", "supporting_child_ids": ["c1"],
            "parent_rank": rank, "warnings": [],
        }

    def test_30_reranks_by_score_desc(self):
        candidates = [self._p("p1", "text A", 1), self._p("p2", "text B", 2)]

        def score_fn(question, texts, config):
            return [1.0 if t == "text B" else -1.0 for t in texts]

        result = hier.rerank_parents("câu hỏi?", candidates, TEST_CONFIG, score_fn=score_fn)
        self.assertEqual(result[0]["parent_id"], "p2")
        self.assertAlmostEqual(result[0]["parent_rerank_score"], 1.0 / (1.0 + math.exp(-1.0)), places=9)

    def test_31_rank_change_computed(self):
        candidates = [self._p("p1", "text A", 1), self._p("p2", "text B", 2)]

        def score_fn(question, texts, config):
            return [-1.0 if t == "text A" else 1.0 for t in texts]

        result = hier.rerank_parents("câu hỏi?", candidates, TEST_CONFIG, score_fn=score_fn)
        p2 = next(r for r in result if r["parent_id"] == "p2")
        self.assertEqual(p2["parent_rerank_rank"], 1)
        self.assertEqual(p2["parent_rank_change"], 2 - 1)

    def test_32_final_parent_top_k_limits_output(self):
        config = dict(TEST_CONFIG, final_parent_top_k=1)
        candidates = [self._p("p1", "A", 1), self._p("p2", "B", 2), self._p("p3", "C", 3)]

        def score_fn(question, texts, config):
            return [0.5, 0.9, 0.1]

        result = hier.rerank_parents("câu hỏi?", candidates, config, score_fn=score_fn)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["parent_id"], "p2")

    def test_33_empty_candidates_returns_empty(self):
        result = hier.rerank_parents("câu hỏi?", [], TEST_CONFIG, score_fn=lambda q, t, c: [])
        self.assertEqual(result, [])

    def test_34_score_count_mismatch_raises_unavailable(self):
        candidates = [self._p("p1", "A", 1)]

        def bad_fn(question, texts, config):
            return [0.1, 0.2]  # sai số lượng

        with self.assertRaises(hier.adv.RerankerUnavailableError):
            hier.rerank_parents("câu hỏi?", candidates, TEST_CONFIG, score_fn=bad_fn)


if __name__ == "__main__":
    unittest.main()
