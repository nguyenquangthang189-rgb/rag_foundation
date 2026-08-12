"""
Test Reciprocal Rank Fusion (RRF) — Buổi 08.

Công thức kiểm tra bằng tay: rrf_score = w_bm25/(k+bm25_rank) + w_sem/(k+sem_rank).
"""

import unittest

from _common import BASE_DIR  # noqa: E402
import advanced_rag as adv  # noqa: E402
import rag  # noqa: E402


def _bm25_row(cid, rank, score=1.0, source="S", ps=1, pe=1, text=None):
    return {
        "chunk_id": cid, "text": text or f"text-{cid}", "source": source,
        "page_start": ps, "page_end": pe, "bm25_rank": rank, "bm25_score": score,
    }


def _sem_row(cid, rank, dist=0.1, source="S", ps=1, pe=1, text=None):
    return {
        "chunk_id": cid, "text": text or f"text-{cid}", "source": source,
        "page_start": ps, "page_end": pe, "semantic_rank": rank, "semantic_distance": dist,
    }


class TestRRF(unittest.TestCase):
    def test_30_formula_exact_arithmetic(self):
        bm25 = [_bm25_row("A", 1), _bm25_row("B", 2)]
        sem = [_sem_row("A", 2), _sem_row("B", 1)]
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)
        by_id = {e["chunk_id"]: e for e in fused}
        expected_a = 1.0 / (60 + 1) + 1.0 / (60 + 2)
        expected_b = 1.0 / (60 + 2) + 1.0 / (60 + 1)
        self.assertAlmostEqual(by_id["A"]["rrf_score"], expected_a, places=10)
        self.assertAlmostEqual(by_id["B"]["rrf_score"], expected_b, places=10)
        # A và B đối xứng -> score bằng nhau, tie-break theo best_rank rồi chunk_id
        self.assertEqual(by_id["A"]["rrf_score"], by_id["B"]["rrf_score"])

    def test_31_union_no_duplicate(self):
        bm25 = [_bm25_row("A", 1), _bm25_row("B", 2)]
        sem = [_sem_row("A", 1), _sem_row("C", 2)]
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)
        ids = [e["chunk_id"] for e in fused]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {"A", "B", "C"})

    def test_32_bm25_only_candidate_kept(self):
        bm25 = [_bm25_row("A", 1)]
        sem = []
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["semantic_rank"], None)
        self.assertEqual(fused[0]["matched_by"], ["bm25"])

    def test_33_semantic_only_candidate_kept(self):
        bm25 = []
        sem = [_sem_row("A", 1)]
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["bm25_rank"], None)
        self.assertEqual(fused[0]["matched_by"], ["semantic"])

    def test_34_weight_zero_removes_branch_contribution(self):
        bm25 = [_bm25_row("A", 1)]
        sem = [_sem_row("A", 1)]
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=0.0, semantic_weight=1.0)
        self.assertAlmostEqual(fused[0]["rrf_score"], 1.0 / 61, places=10)

    def test_35_both_weights_zero_rejected(self):
        with self.assertRaises(rag.ConfigError):
            adv.reciprocal_rank_fusion([_bm25_row("A", 1)], [], rrf_k=60, bm25_weight=0.0, semantic_weight=0.0)

    def test_36_negative_weight_rejected(self):
        with self.assertRaises(rag.ConfigError):
            adv.reciprocal_rank_fusion([_bm25_row("A", 1)], [], rrf_k=60, bm25_weight=-1.0, semantic_weight=1.0)

    def test_37_rrf_k_not_positive_rejected(self):
        with self.assertRaises(rag.ConfigError):
            adv.reciprocal_rank_fusion([_bm25_row("A", 1)], [], rrf_k=0, bm25_weight=1.0, semantic_weight=1.0)

    def test_38_tie_break_deterministic(self):
        # A và B: cùng rrf_score (đối xứng), best_rank bằng nhau -> phải xếp
        # theo chunk_id tăng dần cuối cùng.
        bm25 = [_bm25_row("B", 1), _bm25_row("A", 1)]
        sem = []
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)
        self.assertEqual([e["chunk_id"] for e in fused], ["A", "B"])

    def test_39_metadata_mismatch_fails(self):
        bm25 = [_bm25_row("A", 1, source="Nguồn X")]
        sem = [_sem_row("A", 1, source="Nguồn Y")]
        with self.assertRaises(rag.RetrievalError):
            adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)

    def test_40_fused_rank_assigned_from_1_sorted_desc(self):
        bm25 = [_bm25_row("A", 1), _bm25_row("B", 5)]
        sem = [_sem_row("C", 1)]
        fused = adv.reciprocal_rank_fusion(bm25, sem, rrf_k=60, bm25_weight=1.0, semantic_weight=1.0)
        ranks = [e["fused_rank"] for e in fused]
        self.assertEqual(ranks, list(range(1, len(fused) + 1)))
        scores = [e["rrf_score"] for e in fused]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
