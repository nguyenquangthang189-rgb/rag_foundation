"""
Test hierarchy resolution (Chương/Điều/Khoản/Điểm) + parent building + store I/O.

Không gọi Internet, không dùng Chroma/embedding/reranker thật.
"""

import json
import tempfile
import unittest
from pathlib import Path

from _common import TEST_CONFIG, load_hier_fixture_chunks, build_hier_store  # noqa: E402
import hierarchical_rag as hier  # noqa: E402
import rag  # noqa: E402


class TestDetectHeading(unittest.TestCase):
    def test_01_chuong_dieu_khoan_combo(self):
        chapter, article, clause, point = hier.detect_heading("Chương II. Điều 5. Khoản 1. Nội dung ABC.")
        self.assertEqual((chapter, article, clause), ("II", "5", "1"))

    def test_02_dieu_alone(self):
        chapter, article, clause, point = hier.detect_heading("Điều 9. Khoản 2. Nội dung.")
        self.assertIsNone(chapter)
        self.assertEqual(article, "9")
        self.assertEqual(clause, "2")

    def test_03_no_heading_plain_text(self):
        result = hier.detect_heading("Việc thực hiện phải tuân thủ quy định hiện hành.")
        self.assertEqual(result, (None, None, None, None))

    def test_04_inline_citation_not_mistaken_for_heading(self):
        # "điều 5" xuất hiện GIỮA câu -> không được coi là heading vì không ở đầu text.
        result = hier.detect_heading("Việc thực hiện phải tuân thủ đầy đủ khoản 2 điều 5 ở trên.")
        self.assertEqual(result, (None, None, None, None))

    def test_05_diem_detection(self):
        chapter, article, clause, point = hier.detect_heading("Điểm a. Trường hợp đặc biệt.")
        self.assertEqual(point, "a")

    def test_06_dieu_title_breaks_khoan_adjacency(self):
        # "Điều 7. <tên điều>. Khoản 1..." — Khoản không liền kề nên clause=None
        # (chỉ nhận diện heading khi các thành phần liên tiếp nhau ở đầu text).
        chapter, article, clause, point = hier.detect_heading(
            "Điều 7. Cơ cấu lại thời hạn trả nợ. Khoản 1. Nội dung."
        )
        self.assertEqual(article, "7")
        self.assertIsNone(clause)


class TestSequenceNumber(unittest.TestCase):
    def test_10_extracts_trailing_digits(self):
        self.assertEqual(hier._chunk_sequence_number("hier_x_9"), 9)
        self.assertEqual(hier._chunk_sequence_number("hier_x_10"), 10)
        self.assertEqual(hier._chunk_sequence_number("no_digits"), 0)

    def test_11_numeric_not_lexical_ordering(self):
        # "x_9" < "x_10" theo số, dù so sánh chuỗi thường cho kết quả khác
        # với các trường hợp không cùng số chữ số ở vị trí khác (ví dụ x_2 vs x_10).
        chunks = [
            {"chunk_id": "src_x_10", "strategy": "hierarchical", "source": "S", "page_start": 1, "page_end": 1, "text": "Điều 1. Khoản mười."},
            {"chunk_id": "src_x_2", "strategy": "hierarchical", "source": "S", "page_start": 1, "page_end": 1, "text": "Điều 1. Khoản hai."},
            {"chunk_id": "src_x_9", "strategy": "hierarchical", "source": "S", "page_start": 1, "page_end": 1, "text": "Điều 1. Khoản chín."},
        ]
        children = hier.resolve_hierarchy(chunks)
        order = [c["child_id"] for c in children]
        self.assertEqual(order, ["src_x_2", "src_x_9", "src_x_10"])


class TestResolveHierarchy(unittest.TestCase):
    def setUp(self):
        self.chunks = load_hier_fixture_chunks()
        self.by_id = {c["child_id"]: c for c in hier.resolve_hierarchy(self.chunks)}

    def test_20_heading_inferred_full_combo(self):
        c = self.by_id["hier_a_001"]
        self.assertEqual(c["resolution_method"], "heading_inferred")
        self.assertEqual(c["structural_path"], {"chapter": "II", "article": "5", "clause": "1", "point": None})
        self.assertFalse(c["ambiguous"])

    def test_21_partial_carry_chapter_within_heading(self):
        # a_002 không lặp lại "Chương II" nhưng vẫn heading_inferred (có Điều/Khoản
        # riêng) và chapter được carry từ record trước trong cùng nguồn.
        c = self.by_id["hier_a_002"]
        self.assertEqual(c["resolution_method"], "heading_inferred")
        self.assertEqual(c["structural_path"]["chapter"], "II")
        self.assertEqual(c["structural_path"]["article"], "5")
        self.assertEqual(c["structural_path"]["clause"], "2")

    def test_22_inline_citation_carried_forward_not_heading(self):
        c = self.by_id["hier_a_003"]
        self.assertEqual(c["resolution_method"], "carried_forward")
        self.assertEqual(c["structural_path"], {"chapter": "II", "article": "5", "clause": "2", "point": None})

    def test_23_metadata_precedence_and_conflict_ambiguous(self):
        c = self.by_id["hier_a_004"]
        self.assertEqual(c["resolution_method"], "metadata")
        self.assertEqual(c["structural_path"], {"chapter": "II", "article": "6", "clause": "3", "point": None})
        self.assertTrue(c["ambiguous"])
        self.assertTrue(any("Metadata" in w for w in c["warnings"]))

    def test_24_document_fallback_first_record_no_prior_article(self):
        c = self.by_id["hier_b_002"]
        self.assertEqual(c["resolution_method"], "document_fallback")
        self.assertEqual(c["structural_path"], {"chapter": None, "article": None, "clause": None, "point": None})
        self.assertTrue(c["warnings"])

    def test_25_no_carry_across_different_sources(self):
        # Nguồn B không được thừa hưởng last_article="6" từ nguồn A.
        c = self.by_id["hier_b_002"]
        self.assertIsNone(c["structural_path"]["article"])

    def test_26_fallback_persists_within_source_if_never_resolved(self):
        c = self.by_id["hier_b_010"]
        self.assertEqual(c["resolution_method"], "document_fallback")

    def test_27_sequential_heading_inferred_same_source(self):
        for cid, clause in (("hier_c_001", "1"), ("hier_c_002", "2"), ("hier_c_003", "3")):
            c = self.by_id[cid]
            self.assertEqual(c["resolution_method"], "heading_inferred")
            self.assertEqual(c["structural_path"]["article"], "9")
            self.assertEqual(c["structural_path"]["clause"], clause)

    def test_28_duplicate_chunk_id_raises(self):
        dup = self.chunks + [dict(self.chunks[0])]
        with self.assertRaises(hier.HierarchyError):
            hier.resolve_hierarchy(dup)

    def test_29_every_child_has_required_fields(self):
        for c in self.by_id.values():
            for field in ("child_id", "parent_id", "source", "page_start", "page_end", "text",
                          "structural_path", "resolution_method", "ambiguous", "warnings"):
                self.assertIn(field, c)


class TestBuildParents(unittest.TestCase):
    def _mk(self, cid, source, text, article="5"):
        return {
            "chunk_id": cid, "strategy": "hierarchical", "source": source,
            "page_start": 1, "page_end": 1, "text": text,
        }

    def test_30_window_split_on_char_budget(self):
        # 3 child cùng article, mỗi text 60 ký tự, PARENT_MAX_CHARS=100 -> mỗi
        # window chỉ chứa được 1 child (60+60>100) => 3 window riêng biệt.
        config = dict(TEST_CONFIG, parent_max_chars=100)
        chunks = [
            self._mk("p_001", "S", "Điều 5. Khoản 1. " + "A" * 40),
            self._mk("p_002", "S", "Điều 5. Khoản 2. " + "B" * 40),
            self._mk("p_003", "S", "Điều 5. Khoản 3. " + "C" * 40),
        ]
        children = hier.resolve_hierarchy(chunks)
        parents = hier.build_parents(children, config)
        self.assertEqual(len(parents), 3)
        for p in parents:
            self.assertEqual(len(p["child_ids"]), 1)

    def test_31_window_groups_multiple_children_when_fits(self):
        config = dict(TEST_CONFIG, parent_max_chars=500)
        chunks = [
            self._mk("p_001", "S", "Điều 5. Khoản 1. " + "A" * 40),
            self._mk("p_002", "S", "Điều 5. Khoản 2. " + "B" * 40),
            self._mk("p_003", "S", "Điều 5. Khoản 3. " + "C" * 40),
        ]
        children = hier.resolve_hierarchy(chunks)
        parents = hier.build_parents(children, config)
        self.assertEqual(len(parents), 1)
        self.assertEqual(parents[0]["child_ids"], ["p_001", "p_002", "p_003"])

    def test_32_stable_parent_id_deterministic(self):
        config = dict(TEST_CONFIG, parent_max_chars=500)
        chunks = [self._mk("p_001", "S", "Điều 5. Khoản 1. " + "A" * 40)]
        children1 = hier.resolve_hierarchy(chunks)
        parents1 = hier.build_parents(children1, config)
        children2 = hier.resolve_hierarchy(chunks)
        parents2 = hier.build_parents(children2, config)
        self.assertEqual(parents1[0]["parent_id"], parents2[0]["parent_id"])

    def test_33_oversized_single_child_kept_whole_with_warning(self):
        config = dict(TEST_CONFIG, parent_max_chars=50)
        big_text = "Điều 5. Khoản 1. " + "X" * 200
        chunks = [self._mk("p_001", "S", big_text)]
        children = hier.resolve_hierarchy(chunks)
        parents = hier.build_parents(children, config)
        self.assertEqual(len(parents), 1)
        self.assertIn("oversized_single_child", parents[0]["warnings"])
        self.assertEqual(parents[0]["text"], big_text)  # không bị cắt/tóm tắt

    def test_34_parent_text_is_verbatim_concat_never_summarized(self):
        config = dict(TEST_CONFIG, parent_max_chars=500)
        chunks = [
            self._mk("p_001", "S", "Điều 5. Khoản 1. Nội dung A."),
            self._mk("p_002", "S", "Điều 5. Khoản 2. Nội dung B."),
        ]
        children = hier.resolve_hierarchy(chunks)
        parents = hier.build_parents(children, config)
        self.assertIn("Nội dung A.", parents[0]["text"])
        self.assertIn("Nội dung B.", parents[0]["text"])

    def test_35_one_parent_per_child_invariant(self):
        config = dict(TEST_CONFIG, parent_max_chars=100)
        chunks = [
            self._mk("p_001", "S", "Điều 5. Khoản 1. " + "A" * 40),
            self._mk("p_002", "S", "Điều 5. Khoản 2. " + "B" * 40),
            self._mk("p_003", "S2", "Điều 8. Khoản 1. " + "C" * 40),
        ]
        children = hier.resolve_hierarchy(chunks)
        parents = hier.build_parents(children, config)
        all_child_ids_in_parents = [cid for p in parents for cid in p["child_ids"]]
        self.assertEqual(sorted(all_child_ids_in_parents), sorted(c["chunk_id"] for c in chunks))
        self.assertEqual(len(all_child_ids_in_parents), len(set(all_child_ids_in_parents)))
        for c in children:
            self.assertIsNotNone(c["parent_id"])

    def test_36_different_sources_never_grouped_together(self):
        config = dict(TEST_CONFIG, parent_max_chars=500)
        chunks = [
            self._mk("p_001", "S1", "Điều 5. Khoản 1. Nội dung."),
            self._mk("p_002", "S2", "Điều 5. Khoản 1. Nội dung khác."),
        ]
        children = hier.resolve_hierarchy(chunks)
        parents = hier.build_parents(children, config)
        self.assertEqual(len(parents), 2)
        self.assertNotEqual(parents[0]["source"], parents[1]["source"])


class TestStoreIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.chunks_dir = Path(self.tmp.name) / "chunks"
        self.hier_dir = Path(self.tmp.name) / "hierarchy"
        self.chunks_dir.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_chunks_file(self, chunks):
        with open(self.chunks_dir / "sample.json", "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False)

    def test_40_atomic_write_creates_valid_json(self):
        path = self.hier_dir / "x.json"
        hier._atomic_write_json(path, {"a": 1})
        self.assertTrue(path.exists())
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"a": 1})

    def test_41_status_missing_before_build_no_side_effect(self):
        result = hier.hierarchy_status(chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        self.assertFalse(result["ready"])
        self.assertEqual(result["reason"], "missing")
        self.assertFalse(self.hier_dir.exists())  # status không được mkdir

    def test_42_build_hierarchy_creates_three_files(self):
        self._write_chunks_file(load_hier_fixture_chunks())
        config = dict(TEST_CONFIG, parent_max_chars=220)
        result = hier.build_hierarchy(config=config, chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        self.assertTrue((self.hier_dir / "children.json").exists())
        self.assertTrue((self.hier_dir / "parents.json").exists())
        self.assertTrue((self.hier_dir / "manifest.json").exists())
        self.assertGreater(result["children_count"], 0)
        self.assertGreater(result["parents_count"], 0)

    def test_43_status_ready_after_build_matching_fingerprint(self):
        self._write_chunks_file(load_hier_fixture_chunks())
        config = dict(TEST_CONFIG, parent_max_chars=220)
        hier.build_hierarchy(config=config, chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        result = hier.hierarchy_status(chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        self.assertTrue(result["ready"])
        self.assertEqual(result["reason"], "ok")

    def test_44_status_stale_after_chunks_change(self):
        self._write_chunks_file(load_hier_fixture_chunks())
        config = dict(TEST_CONFIG, parent_max_chars=220)
        hier.build_hierarchy(config=config, chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        # Thêm 1 chunk mới -> fingerprint thay đổi -> stale, chưa rebuild.
        extra = load_hier_fixture_chunks() + [{
            "chunk_id": "hier_new_001", "strategy": "hierarchical", "source": "S-new",
            "page_start": 1, "page_end": 1, "text": "Điều 1. Nội dung mới.",
        }]
        self._write_chunks_file(extra)
        result = hier.hierarchy_status(chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        self.assertFalse(result["ready"])
        self.assertEqual(result["reason"], "stale")

    def test_45_load_store_raises_if_missing(self):
        with self.assertRaises(hier.HierarchyError):
            hier.load_hierarchy_store(hierarchy_dir=self.hier_dir)

    def test_46_load_store_returns_lookup_dicts(self):
        self._write_chunks_file(load_hier_fixture_chunks())
        config = dict(TEST_CONFIG, parent_max_chars=220)
        hier.build_hierarchy(config=config, chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)
        store = hier.load_hierarchy_store(hierarchy_dir=self.hier_dir)
        self.assertIn("children_by_id", store)
        self.assertIn("parents_by_id", store)
        self.assertEqual(len(store["children_by_id"]), len(store["children"]))
        self.assertEqual(len(store["parents_by_id"]), len(store["parents"]))

    def test_47_build_hierarchy_no_hierarchical_chunks_raises(self):
        self._write_chunks_file([{
            "chunk_id": "sem_001", "strategy": "semantic", "source": "S",
            "page_start": 1, "page_end": 1, "text": "Nội dung semantic không phải hierarchical.",
        }])
        config = dict(TEST_CONFIG, parent_max_chars=220)
        with self.assertRaises(hier.HierarchyError):
            hier.build_hierarchy(config=config, chunks_dir=self.chunks_dir, hierarchy_dir=self.hier_dir)


if __name__ == "__main__":
    unittest.main()
