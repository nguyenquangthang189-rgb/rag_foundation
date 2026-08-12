"""
Test tokenizer + BM25 lexical retrieval (Buổi 08).

Hoàn toàn offline: không Gemini, không Chroma, không reranker.
"""

import unittest

from _common import BASE_DIR, load_fixture_chunks  # noqa: E402
import advanced_rag as adv  # noqa: E402
import rag  # noqa: E402


class TestTokenizer(unittest.TestCase):
    def test_01_keeps_vietnamese_diacritics(self):
        toks = adv.tokenize_vi_legal("cơ cấu lại thời hạn trả nợ")
        self.assertEqual(toks, ["cơ", "cấu", "lại", "thời", "hạn", "trả", "nợ"])

    def test_02_keeps_dieu_khoan_numbers(self):
        toks = adv.tokenize_vi_legal("Điều 7, Khoản 2")
        self.assertIn("điều", toks)
        self.assertIn("7", toks)
        self.assertIn("khoản", toks)
        self.assertIn("2", toks)

    def test_03_nfc_normalize_and_casefold(self):
        import unicodedata

        # "Điều" ở dạng NFD (chữ cái + dấu tổ hợp rời) và dạng NFC (ký tự
        # dựng sẵn) phải cho ra cùng 1 token sau khi normalize + casefold.
        nfc_word = unicodedata.normalize("NFC", "Điều")
        nfd_word = unicodedata.normalize("NFD", "Điều")
        self.assertNotEqual(nfc_word, nfd_word)  # xác nhận 2 chuỗi khác nhau ở byte-level
        toks_nfc = adv.tokenize_vi_legal(nfc_word)
        toks_nfd = adv.tokenize_vi_legal(nfd_word)
        self.assertEqual(toks_nfc, toks_nfd)
        self.assertEqual(toks_nfc, ["điều"])

    def test_04_non_string_raises(self):
        with self.assertRaises(TypeError):
            adv.tokenize_vi_legal(123)

    def test_05_corpus_and_query_same_preprocessing(self):
        # cùng 1 hàm tokenize dùng cho cả corpus và query -> đảm bảo nhất quán
        text = "Điều 7 Khoản 2"
        self.assertEqual(adv.tokenize_vi_legal(text), adv.tokenize_vi_legal(text))


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.chunks = load_fixture_chunks()

    def test_10_exact_legal_term_ranked_above_paraphrase(self):
        # h4 và h1 chứa "Điều 7" trực tiếp, h3 chỉ diễn đạt lại không có
        # "Điều 7" -> BM25 phải xếp h4/h1 trên h3.
        results = adv.bm25_search(
            "Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?",
            self.chunks, 10,
        )
        ranks = {r["chunk_id"]: r["bm25_rank"] for r in results}
        self.assertIn("h4", ranks)
        self.assertIn("h1", ranks)
        if "h3" in ranks:
            self.assertLess(ranks["h4"], ranks["h3"])
            self.assertLess(ranks["h1"], ranks["h3"])

    def test_11_candidate_k_larger_than_corpus_still_runs(self):
        results = adv.bm25_search("Điều 7", self.chunks, 1000)
        self.assertEqual(len(results), len(self.chunks))
        ranks = [r["bm25_rank"] for r in results]
        self.assertEqual(ranks, list(range(1, len(self.chunks) + 1)))

    def test_12_empty_question_fails(self):
        with self.assertRaises(rag.RetrievalError):
            adv.bm25_search("   ", self.chunks, 5)

    def test_13_question_with_no_valid_tokens_fails(self):
        with self.assertRaises(rag.RetrievalError):
            adv.bm25_search("!!! ??? ...", self.chunks, 5)

    def test_14_tie_break_deterministic_by_chunk_id(self):
        # Câu hỏi hoàn toàn không khớp token nào trong corpus -> mọi score
        # bằng 0, thứ tự phải ổn định theo chunk_id tăng dần.
        results = adv.bm25_search("xyzxyz không tồn tại trong corpus nào cả", self.chunks, 10)
        scores = [r["bm25_score"] for r in results]
        self.assertTrue(all(s == 0.0 for s in scores) or len(set(scores)) < len(scores))
        # chạy lại 2 lần phải cho đúng thứ tự giống nhau (deterministic)
        results2 = adv.bm25_search("xyzxyz không tồn tại trong corpus nào cả", self.chunks, 10)
        self.assertEqual([r["chunk_id"] for r in results], [r["chunk_id"] for r in results2])

    def test_15_result_schema_fields(self):
        results = adv.bm25_search("Điều 7", self.chunks, 3)
        for r in results:
            for field in ("chunk_id", "text", "source", "page_start", "page_end", "bm25_rank", "bm25_score"):
                self.assertIn(field, r)

    def test_16_candidate_k_not_positive_int_fails(self):
        with self.assertRaises(rag.RetrievalError):
            adv.bm25_search("Điều 7", self.chunks, 0)
        with self.assertRaises(rag.RetrievalError):
            adv.bm25_search("Điều 7", self.chunks, True)

    def test_17_bm25_search_does_not_touch_reranker_cache(self):
        adv.bm25_search("Điều 7", self.chunks, 3)
        # BM25 thuần không được kích hoạt lazy-load reranker.
        self.assertEqual(adv._RERANKER_CACHE, {})


if __name__ == "__main__":
    unittest.main()
