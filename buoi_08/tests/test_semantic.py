"""
Test semantic candidate stage (Buổi 08): mock embedding + temporary Chroma.

Không gọi Gemini thật, không tải reranker, status không tạo collection.
"""

import tempfile
import unittest

from _common import (  # noqa: E402
    TEST_CONFIG, NO_KEY_CONFIG, load_fixture_chunks,
    doc_key, query_key, make_lookup_embed_fn, index_chunks_into_chroma,
)
import advanced_rag as adv  # noqa: E402
import rag  # noqa: E402


class TestSemanticCandidates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.storage_path = self.tmp.name
        self.chunks = load_fixture_chunks("hierarchical")

    def tearDown(self):
        self.tmp.cleanup()

    def _mapping_for(self, question, ranked_chunk_ids):
        """Xây embedding mock sao cho semantic_rank khớp đúng thứ tự mong muốn:
        vector câu hỏi = [1,0,0,...]; chunk đầu tiên gần nhất, xa dần theo sau."""
        dim = TEST_CONFIG["embedding_dim"]
        mapping = {}
        n = len(ranked_chunk_ids)
        for i, cid in enumerate(ranked_chunk_ids):
            chunk = next(c for c in self.chunks if c["chunk_id"] == cid)
            vec = [0.0] * dim
            # giảm dần độ tương đồng cosine với query [1,0,0,...] theo thứ tự i
            vec[0] = 1.0 - (i * 0.1)
            vec[1] = i * 0.1 + 0.01
            mapping[doc_key(chunk["source"], chunk["text"])] = vec
        q_vec = [0.0] * dim
        q_vec[0] = 1.0
        mapping[query_key(question)] = q_vec
        return mapping

    def test_20_top_k_order_and_metadata(self):
        question = "Điều 7 quy định gì?"
        order = ["h1", "h2", "h3", "h4", "h5"]
        embed_fn = make_lookup_embed_fn(self._mapping_for(question, order))
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)

        results = adv.semantic_candidates(
            question, 10, "hierarchical", config=TEST_CONFIG,
            storage_path=self.storage_path, embed_fn=embed_fn,
        )
        self.assertEqual([r["chunk_id"] for r in results], order)
        self.assertEqual([r["semantic_rank"] for r in results], [1, 2, 3, 4, 5])
        for r in results:
            for field in ("chunk_id", "text", "source", "page_start", "page_end", "semantic_rank", "semantic_distance"):
                self.assertIn(field, r)
        # distance phải tăng dần (xa dần) theo rank
        dists = [r["semantic_distance"] for r in results]
        self.assertEqual(dists, sorted(dists))

    def test_21_candidate_k_capped_by_count(self):
        question = "Điều 7 quy định gì?"
        order = ["h1", "h2", "h3", "h4", "h5"]
        embed_fn = make_lookup_embed_fn(self._mapping_for(question, order))
        index_chunks_into_chroma(self.storage_path, self.chunks, "hierarchical", TEST_CONFIG, embed_fn=embed_fn)

        results = adv.semantic_candidates(
            question, 1000, "hierarchical", config=TEST_CONFIG,
            storage_path=self.storage_path, embed_fn=embed_fn,
        )
        self.assertEqual(len(results), len(self.chunks))

    def test_22_collection_missing_fails(self):
        with self.assertRaises(rag.RetrievalError):
            adv.semantic_candidates(
                "Điều 7?", 5, "hierarchical", config=TEST_CONFIG,
                storage_path=self.storage_path, embed_fn=lambda t, c: [[0.0] * TEST_CONFIG["embedding_dim"] for _ in t],
            )

    def test_23_collection_mismatch_blocked(self):
        # Index bằng 1 config (dim khác), rồi query bằng config khác -> phải fail.
        other_config = dict(TEST_CONFIG, embedding_model="model-khac")
        index_chunks_into_chroma(
            self.storage_path, self.chunks, "hierarchical", other_config,
            embed_fn=lambda t, c: [[0.1] * c["embedding_dim"] for _ in t],
        )
        with self.assertRaises(rag.RetrievalError):
            adv.semantic_candidates(
                "Điều 7?", 5, "hierarchical", config=TEST_CONFIG,
                storage_path=self.storage_path,
                embed_fn=lambda t, c: [[0.1] * c["embedding_dim"] for _ in t],
            )

    def test_24_status_readonly_does_not_create_collection(self):
        result = adv.status("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertFalse(result["exists"])
        self.assertEqual(result["count"], 0)
        # gọi status không được tạo collection
        client = rag.get_chroma_client(self.storage_path)
        name = rag.collection_name("hierarchical", TEST_CONFIG["embedding_model"], TEST_CONFIG["embedding_dim"])
        self.assertIsNone(rag.get_existing_collection(client, name))

    def test_25_status_no_api_key_still_runs(self):
        result = adv.status("hierarchical", config=NO_KEY_CONFIG, storage_path=self.storage_path)
        self.assertFalse(result["has_api_key"])
        self.assertFalse(result["exists"])

    def test_26_empty_question_fails(self):
        with self.assertRaises(rag.RetrievalError):
            adv.semantic_candidates("", 5, "hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)

    def test_27_no_fake_vector_without_api_key_when_no_embed_fn(self):
        # Không truyền embed_fn, dùng default_embed_fn thật -> vì thiếu API
        # key hợp lệ (config test không gọi Gemini) nên phải raise, không
        # được âm thầm sinh vector giả.
        index_chunks_into_chroma(
            self.storage_path, self.chunks, "hierarchical", TEST_CONFIG,
            embed_fn=lambda t, c: [[0.1] * c["embedding_dim"] for _ in t],
        )
        with self.assertRaises(Exception):
            adv.semantic_candidates(
                "Điều 7?", 5, "hierarchical", config=NO_KEY_CONFIG, storage_path=self.storage_path,
            )


if __name__ == "__main__":
    unittest.main()
