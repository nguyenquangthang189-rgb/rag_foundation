"""
Test multi-query generator (Buổi 09): build_query_set(), validation, dedup,
legal-reference-preservation check, cache. Không gọi Gemini thật — dùng
query_generator_fn injectable.
"""

import unittest

from _common import TEST_CONFIG, fixed_query_generator_fn, failing_query_generator_fn  # noqa: E402
import hierarchical_rag as hier  # noqa: E402
import rag  # noqa: E402


class TestQueryGeneratorHelpers(unittest.TestCase):
    def test_01_has_legal_reference_true(self):
        self.assertTrue(hier.has_legal_reference("Điều 7 quy định gì về cơ cấu nợ?"))
        self.assertTrue(hier.has_legal_reference("Theo Thông tư 39/2016 thì sao?"))
        self.assertTrue(hier.has_legal_reference("Năm 2023 có gì thay đổi?"))

    def test_02_has_legal_reference_false(self):
        self.assertFalse(hier.has_legal_reference("Ngân hàng có cho vay tiêu dùng không?"))

    def test_03_legal_reference_preserved_true_when_none_in_original(self):
        self.assertTrue(hier.legal_reference_preserved("câu hỏi chung chung", "một biến thể khác"))

    def test_04_legal_reference_preserved_true_when_kept(self):
        self.assertTrue(hier.legal_reference_preserved(
            "Điều 7 quy định gì?", "Nội dung của Điều 7 là gì?"
        ))

    def test_05_legal_reference_preserved_false_when_dropped(self):
        self.assertFalse(hier.legal_reference_preserved(
            "Điều 7 quy định gì?", "Quy định về cơ cấu nợ nói chung là gì?"
        ))


class TestBuildQuerySet(unittest.TestCase):
    def setUp(self):
        self.cache = {}

    def test_10_q0_always_included_unmodified(self):
        result = hier.build_query_set(
            "  Điều 7  quy định gì? ", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn([]), cache=self.cache,
        )
        self.assertEqual(result["queries"][0]["query_id"], "Q0")
        self.assertEqual(result["queries"][0]["origin"], "original")
        self.assertEqual(result["queries"][0]["text"], "Điều 7 quy định gì?")

    def test_11_empty_question_raises(self):
        with self.assertRaises(rag.RetrievalError):
            hier.build_query_set("   ", TEST_CONFIG, query_generator_fn=fixed_query_generator_fn([]), cache=self.cache)

    def test_12_variants_appended_after_q0(self):
        variants = [{"text": "Nội dung Điều 7 là gì?", "focus": "paraphrase"}]
        result = hier.build_query_set(
            "Điều 7 quy định gì?", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        self.assertEqual(len(result["queries"]), 2)
        self.assertEqual(result["queries"][1]["query_id"], "Q1")
        self.assertEqual(result["queries"][1]["origin"], "generated")

    def test_13_dedup_against_q0_and_within_variants(self):
        variants = [
            {"text": "Điều 7 quy định gì?", "focus": "paraphrase"},  # trùng q0 (casefold)
            {"text": "điều 7 quy định gì?", "focus": "paraphrase"},  # trùng q0 (case khác)
            {"text": "Nội dung cụ thể của Điều 7?", "focus": "paraphrase"},
            {"text": "nội dung cụ thể của điều 7?", "focus": "paraphrase"},  # trùng biến thể trước
        ]
        result = hier.build_query_set(
            "Điều 7 quy định gì?", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        texts = [q["text"] for q in result["queries"]]
        self.assertEqual(len(texts), len(set(t.casefold() for t in texts)))
        self.assertEqual(result["dropped_duplicate_count"], 3)

    def test_14_max_count_respected(self):
        config = dict(TEST_CONFIG, multi_query_count=2)
        variants = [
            {"text": f"Biến thể số {i} về Điều 7?", "focus": "paraphrase"} for i in range(5)
        ]
        result = hier.build_query_set(
            "Điều 7 quy định gì?", config,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        self.assertEqual(len(result["queries"]), 3)  # Q0 + 2 variant

    def test_15_max_chars_drops_overlong_variant(self):
        config = dict(TEST_CONFIG, multi_query_max_chars=20)
        variants = [{"text": "Đây là một biến thể quá dài vượt quá giới hạn ký tự cho phép.", "focus": "paraphrase"}]
        result = hier.build_query_set(
            "Điều 7 là gì?", config,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        self.assertEqual(len(result["queries"]), 1)  # chỉ còn Q0

    def test_16_malformed_item_skipped_not_crash(self):
        variants = [{"focus": "paraphrase"}, "not-a-dict", {"text": 123, "focus": "paraphrase"},
                    {"text": "Biến thể hợp lệ về Điều 7?", "focus": "paraphrase"}]
        result = hier.build_query_set(
            "Điều 7 là gì?", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        self.assertEqual(len(result["queries"]), 2)

    def test_17_generator_exception_sets_unavailable_status(self):
        result = hier.build_query_set(
            "Điều 7 là gì?", TEST_CONFIG,
            query_generator_fn=failing_query_generator_fn(RuntimeError("API lỗi giả lập")), cache=self.cache,
        )
        self.assertEqual(result["status"], "query_generation_unavailable")
        self.assertEqual(result["queries"], [result["queries"][0]])  # chỉ Q0
        self.assertEqual(result["queries"][0]["query_id"], "Q0")
        self.assertTrue(result["warnings"])

    def test_18_non_list_return_sets_unavailable_status(self):
        def bad_fn(question, n, config):
            return {"not": "a list"}

        result = hier.build_query_set("Điều 7 là gì?", TEST_CONFIG, query_generator_fn=bad_fn, cache=self.cache)
        self.assertEqual(result["status"], "query_generation_unavailable")

    def test_19_cache_hit_skips_second_generator_call(self):
        call_count = {"n": 0}

        def counting_fn(question, n, config):
            call_count["n"] += 1
            return [{"text": "Biến thể về Điều 7?", "focus": "paraphrase"}]

        r1 = hier.build_query_set("Điều 7 là gì?", TEST_CONFIG, query_generator_fn=counting_fn, cache=self.cache)
        r2 = hier.build_query_set("Điều 7 là gì?", TEST_CONFIG, query_generator_fn=counting_fn, cache=self.cache)
        self.assertFalse(r1["cache_hit"])
        self.assertTrue(r2["cache_hit"])
        self.assertEqual(call_count["n"], 1)
        self.assertEqual(len(r1["queries"]), len(r2["queries"]))

    def test_20_exact_legal_terms_dropped_if_ref_not_preserved(self):
        variants = [
            {"text": "Quy định chung về cơ cấu nợ là gì?", "focus": "exact_legal_terms"},  # mất "Điều 7"
            {"text": "Nội dung Điều 7 quy định gì?", "focus": "exact_legal_terms"},  # giữ "Điều 7"
        ]
        result = hier.build_query_set(
            "Điều 7 quy định gì?", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        texts = [q["text"] for q in result["queries"]]
        self.assertNotIn("Quy định chung về cơ cấu nợ là gì?", texts)
        self.assertIn("Nội dung Điều 7 quy định gì?", texts)
        self.assertEqual(result["dropped_legal_ref_mismatch_count"], 1)
        self.assertTrue(any("exact_legal_terms" in w for w in result["warnings"]))

    def test_21_paraphrase_focus_not_subject_to_legal_ref_check(self):
        variants = [{"text": "Quy định chung về cơ cấu nợ là gì?", "focus": "paraphrase"}]
        result = hier.build_query_set(
            "Điều 7 quy định gì?", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        self.assertEqual(len(result["queries"]), 2)
        self.assertEqual(result["dropped_legal_ref_mismatch_count"], 0)

    def test_22_missing_focus_defaults_to_paraphrase(self):
        variants = [{"text": "Một biến thể không khai báo focus."}]
        result = hier.build_query_set(
            "Câu hỏi chung chung?", TEST_CONFIG,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        self.assertEqual(result["queries"][1]["focus"], "paraphrase")

    def test_23_query_ids_sequential(self):
        variants = [{"text": f"Biến thể {i} về X?", "focus": "paraphrase"} for i in range(3)]
        config = dict(TEST_CONFIG, multi_query_count=3)
        result = hier.build_query_set(
            "Câu hỏi X là gì?", config,
            query_generator_fn=fixed_query_generator_fn(variants), cache=self.cache,
        )
        ids = [q["query_id"] for q in result["queries"]]
        self.assertEqual(ids, ["Q0", "Q1", "Q2", "Q3"])


if __name__ == "__main__":
    unittest.main()
