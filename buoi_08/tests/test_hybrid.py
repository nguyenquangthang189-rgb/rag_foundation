"""
Test hybrid_search() end-to-end: BM25 (fixture, in-memory) + semantic (mock
embedding + temporary Chroma) -> RRF fusion, và pipeline trace.
"""

import tempfile
import unittest

from _common import TEST_CONFIG, load_fixture_chunks, doc_key, query_key, make_lookup_embed_fn, index_chunks_into_chroma  # noqa: E402
import advanced_rag as adv  # noqa: E402


class TestHybridSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = self.tmp.name
        self.chunks = load_fixture_chunks("hierarchical")  # h1,h2,h3,h4,h5

    def tearDown(self):
        self.tmp.cleanup()

    def _semantic_mapping(self, question, order):
        dim = TEST_CONFIG["embedding_dim"]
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
        return mapping

    def test_70_trace_counts_and_overlap(self):
        question = "Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?"
        # semantic xếp hạng: h3 (paraphrase) đứng đầu, rồi h1,h2,h4,h5
        sem_order = ["h3", "h1", "h2", "h4", "h5"]
        embed_fn = make_lookup_embed_fn(self._semantic_mapping(question, sem_order))
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)

        cfg = dict(TEST_CONFIG, bm25_candidates=3, semantic_candidates=3)
        hy = adv.hybrid_search(
            question, "hierarchical", config=cfg, storage_path=self.storage_path,
            embed_fn=embed_fn, chunks=self.chunks,
        )
        self.assertEqual(hy["trace"]["bm25_candidate_count"], 3)
        self.assertEqual(hy["trace"]["semantic_candidate_count"], 3)
        bm25_ids = {r["chunk_id"] for r in hy["bm25_results"]}
        sem_ids = {r["chunk_id"] for r in hy["semantic_results"]}
        self.assertEqual(hy["trace"]["overlap_count"], len(bm25_ids & sem_ids))
        self.assertEqual(hy["trace"]["union_count"], len(bm25_ids | sem_ids))
        self.assertEqual(hy["trace"]["fused_count"], len(hy["fused"]))
        for stage in ("tokenize_bm25", "semantic", "fusion"):
            self.assertIn(stage, hy["trace"]["latency_ms"])

    def test_71_fused_rank_from_1(self):
        question = "Điều 7?"
        sem_order = ["h1", "h2", "h3", "h4", "h5"]
        embed_fn = make_lookup_embed_fn(self._semantic_mapping(question, sem_order))
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)

        hy = adv.hybrid_search(
            question, "hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
            embed_fn=embed_fn, chunks=self.chunks,
        )
        ranks = [e["fused_rank"] for e in hy["fused"]]
        self.assertEqual(ranks, list(range(1, len(hy["fused"]) + 1)))

    def test_72_retrievers_called_exactly_once(self):
        question = "Điều 7?"
        sem_order = ["h1", "h2", "h3", "h4", "h5"]
        embed_fn = make_lookup_embed_fn(self._semantic_mapping(question, sem_order))
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)

        call_count = {"n": 0}
        real = embed_fn

        def counting_embed_fn(texts, config):
            call_count["n"] += 1
            return real(texts, config)

        adv.hybrid_search(
            question, "hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
            embed_fn=counting_embed_fn, chunks=self.chunks,
        )
        # Chỉ 1 lần gọi embed cho query (semantic candidates gọi embed_query_text 1 lần)
        self.assertEqual(call_count["n"], 1)


if __name__ == "__main__":
    unittest.main()
