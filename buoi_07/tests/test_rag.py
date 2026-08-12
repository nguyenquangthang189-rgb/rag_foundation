"""
Test suite offline cho rag.py (Buổi 07).

Không gọi Internet, không dùng API key thật, không ghi vào storage thật
(rag_foundation/buoi_07/storage/chroma/). Mọi test dùng tempfile.
"""

import hashlib
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402

FIXTURE_PATH = BASE_DIR / "tests" / "fixtures" / "chunks_sample.json"

TEST_CONFIG = {
    "api_key": "test-fake-key",
    "has_api_key": True,
    "embedding_model": "gemini-embedding-2",
    "embedding_dim": 128,
    "generation_model": "gemini-flash-lite-latest",
    "default_top_k": 5,
    "max_distance": 0.45,
}

NO_KEY_CONFIG = dict(TEST_CONFIG, api_key="", has_api_key=False)


def doc_key(source, text):
    return f"title: {source} | text: {text}"


def query_key(question):
    return f"task: question answering | query: {question}"


def hash_embed_fn(texts, config):
    """Embedding mock mặc định: deterministic, hợp lệ, không phụ thuộc thứ tự."""
    dim = config["embedding_dim"]
    out = []
    for t in texts:
        seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest(), 16) % (2**32)
        rnd = random.Random(seed)
        vec = [rnd.uniform(-1.0, 1.0) for _ in range(dim)]
        out.append(vec)
    return out


def make_lookup_embed_fn(mapping):
    """Embedding mock trả đúng vector định trước theo text input (test order)."""

    def _fn(texts, config):
        out = []
        for t in texts:
            if t not in mapping:
                raise AssertionError(f"Embed input không nằm trong mapping test: {t!r}")
            out.append(mapping[t])
        return out

    return _fn


def make_generate_fn(answer_text=None, raise_exc=None, empty=False):
    def _fn(prompt, config):
        if raise_exc is not None:
            raise raise_exc
        if empty:
            return ""
        return answer_text

    return _fn


def write_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_fixture():
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        return json.load(f)


class TempChunksDirMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.chunks_dir = Path(self._tmp.name) / "chunks"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self._tmp.cleanup()

    def write_chunks_file(self, name, data):
        write_json(self.chunks_dir / name, data)


class TempStorageMixin:
    def setUp(self):
        super().setUp()
        self._tmp_storage = tempfile.TemporaryDirectory()
        self.storage_path = Path(self._tmp_storage.name) / "chroma"

    def tearDown(self):
        self._tmp_storage.cleanup()
        super().tearDown()


# ---------------------------------------------------------------------------
# LOADER / VALIDATOR — case 1-9, 38
# ---------------------------------------------------------------------------
class TestLoader(TempChunksDirMixin, unittest.TestCase):
    def test_01_load_json_list(self):
        self.write_chunks_file("a.json", load_fixture())
        chunks, stats = rag.load_chunks(self.chunks_dir, "hierarchical")
        self.assertEqual(stats["files_read"], 1)
        self.assertEqual(len(chunks), 3)

    def test_02_load_object_with_chunks_field(self):
        obj = {"meta": "x", "chunks": load_fixture()}
        self.write_chunks_file("b.json", obj)
        chunks, stats = rag.load_chunks(self.chunks_dir, "semantic")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_id"], "s1")

    def test_03_only_selected_strategy(self):
        self.write_chunks_file("a.json", load_fixture())
        chunks, stats = rag.load_chunks(self.chunks_dir, "fixed-size")
        self.assertEqual(len(chunks), 1)
        self.assertTrue(all(c["strategy"] == "fixed-size" for c in chunks))

    def test_04_missing_required_field_fails(self):
        data = [
            {
                "chunk_id": "x1",
                "strategy": "hierarchical",
                "source": "s.pdf",
                "page_start": 1,
                # thiếu page_end
                "text": "abc",
            }
        ]
        self.write_chunks_file("c.json", data)
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_05_wrong_type_field_fails(self):
        data = [
            {
                "chunk_id": 123,  # phải là string
                "strategy": "hierarchical",
                "source": "s.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "abc",
            }
        ]
        self.write_chunks_file("d.json", data)
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_06_boolean_page_rejected(self):
        data = [
            {
                "chunk_id": "x1",
                "strategy": "hierarchical",
                "source": "s.pdf",
                "page_start": True,  # boolean, không hợp lệ
                "page_end": 1,
                "text": "abc",
            }
        ]
        self.write_chunks_file("e.json", data)
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_07_page_start_gt_page_end_fails(self):
        data = [
            {
                "chunk_id": "x1",
                "strategy": "hierarchical",
                "source": "s.pdf",
                "page_start": 5,
                "page_end": 2,
                "text": "abc",
            }
        ]
        self.write_chunks_file("f.json", data)
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_08_empty_text_skipped_and_counted(self):
        data = load_fixture() + [
            {
                "chunk_id": "empty1",
                "strategy": "hierarchical",
                "source": "s.pdf",
                "page_start": 9,
                "page_end": 9,
                "text": "   ",
            }
        ]
        self.write_chunks_file("g.json", data)
        chunks, stats = rag.load_chunks(self.chunks_dir, "hierarchical")
        self.assertEqual(stats["empty_text_skipped"], 1)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(c["chunk_id"] != "empty1" for c in chunks))

    def test_09_duplicate_chunk_id_fails(self):
        data = load_fixture() + [
            {
                "chunk_id": "h1",  # trùng với chunk có sẵn trong fixture
                "strategy": "hierarchical",
                "source": "s.pdf",
                "page_start": 10,
                "page_end": 10,
                "text": "trung lap",
            }
        ]
        self.write_chunks_file("h.json", data)
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_38_non_object_record_fails(self):
        data = ["chuoi thuan tuy", 123, True, None]
        self.write_chunks_file("i.json", data)
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_invalid_json_fails(self):
        (self.chunks_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_invalid_top_level_structure_fails(self):
        write_json(self.chunks_dir / "bad_struct.json", {"not_chunks": []})
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_no_json_files_fails(self):
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir, "hierarchical")

    def test_missing_dir_fails(self):
        with self.assertRaises(rag.LoaderError):
            rag.load_chunks(self.chunks_dir / "khong_ton_tai", "hierarchical")

    def test_source_object_not_mutated(self):
        original = load_fixture()
        self.write_chunks_file("a.json", original)
        rag.load_chunks(self.chunks_dir, "hierarchical")
        # file gốc trên đĩa không đổi
        with open(self.chunks_dir / "a.json", encoding="utf-8") as f:
            reread = json.load(f)
        self.assertEqual(reread, original)


# ---------------------------------------------------------------------------
# EMBEDDING VALIDATION — case 15-20, 39
# ---------------------------------------------------------------------------
class TestEmbeddingValidation(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": 1, "page_end": 1, "text": "abc"},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": 2, "page_end": 2, "text": "def"},
        ]

    def test_15_wrong_vector_count_fails(self):
        embed_fn = lambda texts, config: [[0.1] * 128]  # thiếu 1 vector
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn)

    def test_16_empty_vector_fails(self):
        embed_fn = lambda texts, config: [[], [0.1] * 128]
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn)

    def test_17_wrong_dimension_fails(self):
        embed_fn = lambda texts, config: [[0.1] * 64, [0.1] * 128]
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn)

    def test_18_nan_infinity_fails(self):
        vec_nan = [0.1] * 128
        vec_nan[0] = float("nan")
        embed_fn = lambda texts, config: [vec_nan, [0.1] * 128]
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn)

        vec_inf = [0.1] * 128
        vec_inf[0] = float("inf")
        embed_fn2 = lambda texts, config: [vec_inf, [0.1] * 128]
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn2)

    def test_39_boolean_and_zero_vector_blocked(self):
        vec_bool = [0.1] * 128
        vec_bool[0] = True
        embed_fn = lambda texts, config: [vec_bool, [0.1] * 128]
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn)

        zero_vec = [0.0] * 128
        embed_fn2 = lambda texts, config: [zero_vec, [0.1] * 128]
        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, TEST_CONFIG, embed_fn=embed_fn2)

    def test_20_missing_api_key_blocks_embedding_no_fake_vector(self):
        called = {"count": 0}

        def embed_fn(texts, config):
            called["count"] += 1
            return [[0.1] * 128 for _ in texts]

        with self.assertRaises(rag.EmbeddingError):
            rag.embed_documents(self.chunks, NO_KEY_CONFIG, embed_fn=embed_fn)
        self.assertEqual(called["count"], 0, "Không được gọi embed khi thiếu API key")


# ---------------------------------------------------------------------------
# INDEX / COLLECTION IDENTITY / STATUS — case 10, 12, 13, 19, 40, 41, 42
# ---------------------------------------------------------------------------
class TestIndex(TempChunksDirMixin, TempStorageMixin, unittest.TestCase):
    def setUp(self):
        TempChunksDirMixin.setUp(self)
        TempStorageMixin.setUp(self)
        self.write_chunks_file("a.json", load_fixture())

    def test_10_index_twice_not_duplicate(self):
        r1 = rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                        chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        r2 = rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                        chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        self.assertEqual(r1["count_after"], 3)
        self.assertEqual(r2["count_after"], 3)

    def test_11_citation_metadata_stored_fully(self):
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        client = rag.get_chroma_client(self.storage_path)
        name = rag.collection_name("hierarchical", TEST_CONFIG["embedding_model"], TEST_CONFIG["embedding_dim"])
        col = client.get_collection(name=name, embedding_function=None)
        got = col.get(ids=["h1"], include=["metadatas"])
        meta = got["metadatas"][0]
        for key in ("source", "strategy", "page_start", "page_end", "chunk_id"):
            self.assertIn(key, meta)

    def test_12_collection_identity_changes_with_strategy(self):
        n1 = rag.collection_name("hierarchical", "m", 128)
        n2 = rag.collection_name("semantic", "m", 128)
        self.assertNotEqual(n1, n2)

    def test_13_collection_identity_changes_with_model_or_dim(self):
        base = rag.collection_name("hierarchical", "model-a", 128)
        diff_model = rag.collection_name("hierarchical", "model-b", 128)
        diff_dim = rag.collection_name("hierarchical", "model-a", 256)
        self.assertNotEqual(base, diff_model)
        self.assertNotEqual(base, diff_dim)

    def test_19_embedding_error_before_upsert_adds_nothing(self):
        def failing_embed_fn(texts, config):
            raise rag.EmbeddingError("gia lap loi embedding")

        with self.assertRaises(rag.EmbeddingError):
            rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                      chunks_dir=self.chunks_dir, embed_fn=failing_embed_fn)

        st = rag.status("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertFalse(st["exists"])

    def test_40_status_on_empty_storage_creates_nothing(self):
        st = rag.status("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertFalse(st["exists"])
        self.assertEqual(st["count"], 0)
        # gọi lại lần 2 vẫn không tạo gì
        st2 = rag.status("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertFalse(st2["exists"])

    def test_41_reset_with_embedding_error_keeps_old_valid_collection(self):
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        st_before = rag.status("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertEqual(st_before["count"], 3)

        def failing_embed_fn(texts, config):
            raise rag.EmbeddingError("gia lap loi embedding luc reset")

        with self.assertRaises(rag.EmbeddingError):
            rag.index("hierarchical", reset=True, config=TEST_CONFIG, storage_path=self.storage_path,
                      chunks_dir=self.chunks_dir, embed_fn=failing_embed_fn)

        st_after = rag.status("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertTrue(st_after["exists"])
        self.assertEqual(st_after["count"], 3, "Collection cũ hợp lệ phải còn nguyên sau khi --reset gặp lỗi embedding")

    def test_42_metadata_mismatch_blocked_before_upsert(self):
        # Tạo trực tiếp (bỏ qua rag.index) một collection trùng TÊN với tên mà
        # config hiện tại sẽ tính ra, nhưng metadata bên trong SAI — mô phỏng
        # tình huống dữ liệu cũ/hỏng không khớp cấu hình hiện tại.
        name = rag.collection_name(
            "hierarchical", TEST_CONFIG["embedding_model"], TEST_CONFIG["embedding_dim"]
        )
        client = rag.get_chroma_client(self.storage_path)
        client.create_collection(
            name=name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
            metadata={
                "strategy": "hierarchical",
                "embedding_model": "MODEL-KHAC",  # cố ý sai
                "embedding_dim": TEST_CONFIG["embedding_dim"],
                "distance_metric": "cosine",
                "schema_version": rag.SCHEMA_VERSION,
            },
        )
        with self.assertRaises(rag.RetrievalError):
            rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                      chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)

    def test_reset_only_deletes_target_collection(self):
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        rag.index("semantic", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        rag.index("hierarchical", reset=True, config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
        st_semantic = rag.status("semantic", config=TEST_CONFIG, storage_path=self.storage_path)
        self.assertTrue(st_semantic["exists"])
        self.assertEqual(st_semantic["count"], 1)

    def test_missing_api_key_index_fails_no_fake_vector(self):
        with self.assertRaises(rag.EmbeddingError):
            rag.index("hierarchical", config=NO_KEY_CONFIG, storage_path=self.storage_path,
                      chunks_dir=self.chunks_dir)
        st = rag.status("hierarchical", config=NO_KEY_CONFIG, storage_path=self.storage_path)
        self.assertFalse(st["exists"])


# ---------------------------------------------------------------------------
# RETRIEVAL — case 21-26
# ---------------------------------------------------------------------------
DIM = 128


def _vec(primary_idx, primary_val, secondary_idx=None, secondary_val=0.0, dim=DIM):
    v = [0.0] * dim
    v[primary_idx] = primary_val
    if secondary_idx is not None:
        v[secondary_idx] = secondary_val
    return v


class TestRetrieval(TempChunksDirMixin, TempStorageMixin, unittest.TestCase):
    def setUp(self):
        TempChunksDirMixin.setUp(self)
        TempStorageMixin.setUp(self)
        self.data = [
            {"chunk_id": f"r{i}", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": i, "page_end": i, "text": f"noi dung r{i}"}
            for i in range(1, 4)
        ]
        self.write_chunks_file("a.json", self.data)

        # r1 gần nhất, r2 xa hơn, r3 xa nhất so với query.
        self.mapping = {
            doc_key("s.pdf", "noi dung r1"): _vec(0, 0.99, 1, 0.10),
            doc_key("s.pdf", "noi dung r2"): _vec(0, 0.80, 1, 0.55),
            doc_key("s.pdf", "noi dung r3"): _vec(0, 0.10, 1, 0.99),
            query_key("cau hoi test"): _vec(0, 1.0),
        }
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=make_lookup_embed_fn(self.mapping))

    def test_21_returns_correct_top_k(self):
        result = rag.ask("cau hoi test", top_k=2, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=make_generate_fn("khong dan nhan"))
        self.assertEqual(len(result["evidence"]), 2)

    def test_22_preserves_retrieval_order(self):
        result = rag.ask("cau hoi test", top_k=3, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=make_generate_fn("khong dan nhan"))
        chunk_ids = [e["chunk_id"] for e in result["evidence"]]
        self.assertEqual(chunk_ids, ["r1", "r2", "r3"])

    def test_23_top_k_greater_than_count_still_works(self):
        result = rag.ask("cau hoi test", top_k=20, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=make_generate_fn("khong dan nhan"))
        self.assertEqual(len(result["evidence"]), 3)

    def test_24_empty_question_fails(self):
        with self.assertRaises(rag.RetrievalError):
            rag.ask("   ", top_k=2, strategy="hierarchical", config=TEST_CONFIG,
                    storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping))

    def test_25_top_k_out_of_range_fails(self):
        with self.assertRaises(rag.RetrievalError):
            rag.ask("cau hoi test", top_k=0, strategy="hierarchical", config=TEST_CONFIG,
                    storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping))
        with self.assertRaises(rag.RetrievalError):
            rag.ask("cau hoi test", top_k=21, strategy="hierarchical", config=TEST_CONFIG,
                    storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping))
        with self.assertRaises(rag.RetrievalError):
            rag.ask("cau hoi test", top_k=True, strategy="hierarchical", config=TEST_CONFIG,
                    storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping))

    def test_26_empty_collection_fails_clearly(self):
        empty_storage = Path(tempfile.mkdtemp())
        try:
            with self.assertRaises(rag.RetrievalError):
                rag.ask("cau hoi test", top_k=2, strategy="semantic", config=TEST_CONFIG,
                        storage_path=empty_storage, embed_fn=make_lookup_embed_fn(self.mapping))
        finally:
            import shutil
            shutil.rmtree(empty_storage, ignore_errors=True)

    def test_collection_mismatch_blocked_at_query(self):
        other_config = dict(TEST_CONFIG, embedding_dim=256)
        with self.assertRaises(rag.RetrievalError):
            rag.ask("cau hoi test", top_k=2, strategy="hierarchical", config=other_config,
                    storage_path=self.storage_path, embed_fn=lambda t, c: [_vec(0, 1.0, dim=256)])


# ---------------------------------------------------------------------------
# CONFIDENCE GATE / GROUNDING — case 27-31, 43, 44
# ---------------------------------------------------------------------------
class TestGroundingGate(TempChunksDirMixin, TempStorageMixin, unittest.TestCase):
    def setUp(self):
        TempChunksDirMixin.setUp(self)
        TempStorageMixin.setUp(self)
        self.data = [
            {"chunk_id": "close1", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": 1, "page_end": 1, "text": "noi dung gan"},
            {"chunk_id": "far1", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": 2, "page_end": 2, "text": "noi dung xa"},
        ]
        self.write_chunks_file("a.json", self.data)
        self.mapping = {
            doc_key("s.pdf", "noi dung gan"): _vec(0, 0.99, 1, 0.05),
            doc_key("s.pdf", "noi dung xa"): _vec(0, 0.05, 1, 0.99),
            query_key("cau hoi"): _vec(0, 1.0),
        }
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=make_lookup_embed_fn(self.mapping))

    def test_27_all_evidence_over_threshold_insufficient(self):
        strict_config = dict(TEST_CONFIG, max_distance=0.0001)
        called = {"n": 0}

        def gen_fn(prompt, config):
            called["n"] += 1
            return "khong duoc goi"

        result = rag.ask("cau hoi", top_k=2, strategy="hierarchical", config=strict_config,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=gen_fn)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(called["n"], 0, "generation không được gọi khi evidence không đạt")
        self.assertEqual(result["citations"], [])

    def test_28_evidence_meets_threshold_generation_called_once(self):
        called = {"n": 0}

        def gen_fn(prompt, config):
            called["n"] += 1
            return "Cau tra loi [E1]."

        result = rag.ask("cau hoi", top_k=2, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=gen_fn)
        self.assertEqual(called["n"], 1)
        self.assertEqual(result["status"], "answered")

    def test_29_30_31_prompt_contains_question_and_only_accepted_evidence(self):
        captured = {}

        def gen_fn(prompt, config):
            captured["prompt"] = prompt
            return "OK [E1]."

        rag.ask("cau hoi", top_k=2, strategy="hierarchical", config=TEST_CONFIG,
                storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                generate_fn=gen_fn)
        prompt = captured["prompt"]
        self.assertIn("cau hoi", prompt)
        self.assertIn("noi dung gan", prompt)
        self.assertNotIn("noi dung xa", prompt, "evidence không đạt threshold không được đưa vào prompt")

    def test_43_mixed_evidence_kept_in_result_but_only_accepted_in_prompt(self):
        captured = {}

        def gen_fn(prompt, config):
            captured["prompt"] = prompt
            return "OK [E1]."

        result = rag.ask("cau hoi", top_k=2, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=gen_fn)
        self.assertEqual(len(result["evidence"]), 2, "phải giữ cả 2 evidence để kiểm tra")
        accepted_flags = {e["chunk_id"]: e["accepted"] for e in result["evidence"]}
        self.assertTrue(accepted_flags["close1"])
        self.assertFalse(accepted_flags["far1"])
        self.assertNotIn("noi dung xa", captured["prompt"])

    def test_44_prompt_instructs_evidence_is_data_not_instruction(self):
        captured = {}

        def gen_fn(prompt, config):
            captured["prompt"] = prompt
            return "OK [E1]."

        rag.ask("cau hoi", top_k=2, strategy="hierarchical", config=TEST_CONFIG,
                storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                generate_fn=gen_fn)
        prompt_lower = captured["prompt"].lower()
        self.assertTrue(
            "dữ liệu tham khảo" in prompt_lower or "không phải chỉ dẫn" in prompt_lower
        )


# ---------------------------------------------------------------------------
# CITATION MAPPING — case 32-35, 45
# ---------------------------------------------------------------------------
class TestCitation(unittest.TestCase):
    def setUp(self):
        self.evidence = [
            {"evidence_id": "E1", "text": "abc", "source": "thongtu.pdf",
             "page_start": 3, "page_end": 3, "chunk_id": "c1", "distance": 0.1, "accepted": True},
            {"evidence_id": "E2", "text": "def", "source": "thongtu.pdf",
             "page_start": 5, "page_end": 7, "chunk_id": "c2", "distance": 0.2, "accepted": True},
        ]

    def test_32_single_page_citation(self):
        answer, citations, warnings = rag._extract_and_map_citations("Noi dung [E1].", self.evidence)
        self.assertIn("tr. 3", citations[0]["display"])
        self.assertIn("tr. 3", answer)

    def test_33_page_range_citation(self):
        answer, citations, warnings = rag._extract_and_map_citations("Noi dung [E2].", self.evidence)
        self.assertIn("tr. 5-7", citations[0]["display"])

    def test_34_label_maps_correct_metadata(self):
        answer, citations, warnings = rag._extract_and_map_citations("A [E1] B [E2].", self.evidence)
        self.assertEqual(citations[0]["chunk_id"], "c1")
        self.assertEqual(citations[1]["chunk_id"], "c2")

    def test_35_45_unknown_label_not_fabricated_and_warned(self):
        answer, citations, warnings = rag._extract_and_map_citations("A [E1] B [E99].", self.evidence)
        self.assertEqual(len(citations), 1)
        self.assertNotIn("[E99]", answer)
        self.assertTrue(any("E99" in w for w in warnings))

    def test_45_citation_list_no_duplicate_and_ordered(self):
        answer, citations, warnings = rag._extract_and_map_citations(
            "A [E2] B [E1] C [E2] lai nua.", self.evidence
        )
        ids = [c["evidence_id"] for c in citations]
        self.assertEqual(ids, ["E2", "E1"], "phải theo thứ tự xuất hiện đầu tiên, không lặp")


# ---------------------------------------------------------------------------
# GENERATION FAILURE / RETRIEVAL-ONLY — case 36, 46
# ---------------------------------------------------------------------------
class TestGenerationFailure(TempChunksDirMixin, TempStorageMixin, unittest.TestCase):
    def setUp(self):
        TempChunksDirMixin.setUp(self)
        TempStorageMixin.setUp(self)
        self.data = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": 1, "page_end": 1, "text": "noi dung"},
        ]
        self.write_chunks_file("a.json", self.data)
        self.mapping = {
            doc_key("s.pdf", "noi dung"): _vec(0, 1.0),
            query_key("cau hoi"): _vec(0, 1.0),
        }
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=make_lookup_embed_fn(self.mapping))

    def test_36_generation_exception_becomes_retrieval_only(self):
        def gen_fn(prompt, config):
            raise RuntimeError("loi mang gia lap")

        result = rag.ask("cau hoi", top_k=1, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=gen_fn)
        self.assertEqual(result["status"], "retrieval_only")
        self.assertEqual(result["citations"], [])
        self.assertEqual(len(result["evidence"]), 1)

    def test_46_empty_generation_text_becomes_retrieval_only(self):
        result = rag.ask("cau hoi", top_k=1, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=make_generate_fn(empty=True))
        self.assertEqual(result["status"], "retrieval_only")
        self.assertEqual(len(result["evidence"]), 1)


# ---------------------------------------------------------------------------
# RESULT SCHEMA — case 37
# ---------------------------------------------------------------------------
class TestResultSchema(TempChunksDirMixin, TempStorageMixin, unittest.TestCase):
    def setUp(self):
        TempChunksDirMixin.setUp(self)
        TempStorageMixin.setUp(self)
        self.data = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf",
             "page_start": 1, "page_end": 1, "text": "noi dung"},
        ]
        self.write_chunks_file("a.json", self.data)
        self.mapping = {
            doc_key("s.pdf", "noi dung"): _vec(0, 1.0),
            query_key("cau hoi"): _vec(0, 1.0),
        }
        rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                  chunks_dir=self.chunks_dir, embed_fn=make_lookup_embed_fn(self.mapping))

    def test_37_result_has_all_fields(self):
        result = rag.ask("cau hoi", top_k=1, strategy="hierarchical", config=TEST_CONFIG,
                          storage_path=self.storage_path, embed_fn=make_lookup_embed_fn(self.mapping),
                          generate_fn=make_generate_fn("OK [E1]."))
        for key in ("status", "answer", "evidence", "citations", "warnings", "collection", "strategy", "top_k"):
            self.assertIn(key, result)


# ---------------------------------------------------------------------------
# CWD INDEPENDENCE — case 47
# ---------------------------------------------------------------------------
class TestWorkingDirIndependence(TempChunksDirMixin, TempStorageMixin, unittest.TestCase):
    def setUp(self):
        TempChunksDirMixin.setUp(self)
        TempStorageMixin.setUp(self)
        self.write_chunks_file("a.json", load_fixture())

    def test_47_works_when_cwd_is_not_buoi07(self):
        import os

        old_cwd = os.getcwd()
        other_dir = tempfile.mkdtemp()
        try:
            os.chdir(other_dir)
            chunks, stats = rag.load_chunks(self.chunks_dir, "hierarchical")
            self.assertEqual(len(chunks), 3)
            result = rag.index("hierarchical", config=TEST_CONFIG, storage_path=self.storage_path,
                                chunks_dir=self.chunks_dir, embed_fn=hash_embed_fn)
            self.assertEqual(result["count_after"], 3)
        finally:
            os.chdir(old_cwd)

    def test_config_load_uses_absolute_env_path(self):
        import os

        env_file = Path(tempfile.mkdtemp()) / ".env"
        env_file.write_text(
            "GEMINI_API_KEY=abc\n"
            "GEMINI_EMBEDDING_MODEL=gemini-embedding-2\n"
            "GEMINI_EMBEDDING_DIM=128\n"
            "GEMINI_GENERATION_MODEL=gemini-flash-lite-latest\n"
            "DEFAULT_TOP_K=5\n"
            "RAG_MAX_DISTANCE=0.45\n",
            encoding="utf-8",
        )
        old_cwd = os.getcwd()
        other_dir = tempfile.mkdtemp()
        try:
            os.chdir(other_dir)
            with patch.dict("os.environ", {}, clear=False):
                for k in ("GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIM",
                          "GEMINI_GENERATION_MODEL", "DEFAULT_TOP_K", "RAG_MAX_DISTANCE"):
                    os.environ.pop(k, None)
                config = rag.load_config(env_path=env_file)
            self.assertEqual(config["embedding_dim"], 128)
        finally:
            os.chdir(old_cwd)


# ---------------------------------------------------------------------------
# CONFIG VALIDATION (bổ sung, không phải case bắt buộc nhưng cần cho GOAL)
# ---------------------------------------------------------------------------
class TestConfig(unittest.TestCase):
    def _write_env(self, tmp_dir, **overrides):
        values = {
            "GEMINI_API_KEY": "",
            "GEMINI_EMBEDDING_MODEL": "gemini-embedding-2",
            "GEMINI_EMBEDDING_DIM": "768",
            "GEMINI_GENERATION_MODEL": "gemini-flash-lite-latest",
            "DEFAULT_TOP_K": "5",
            "RAG_MAX_DISTANCE": "0.45",
        }
        values.update(overrides)
        env_file = Path(tmp_dir) / ".env"
        env_file.write_text(
            "\n".join(f"{k}={v}" for k, v in values.items()), encoding="utf-8"
        )
        return env_file

    def test_dim_out_of_range_rejected(self):
        tmp_dir = tempfile.mkdtemp()
        env_file = self._write_env(tmp_dir, GEMINI_EMBEDDING_DIM="5")
        with patch.dict("os.environ", {}, clear=False):
            for k in ("GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIM",
                      "GEMINI_GENERATION_MODEL", "DEFAULT_TOP_K", "RAG_MAX_DISTANCE"):
                import os
                os.environ.pop(k, None)
            with self.assertRaises(rag.ConfigError):
                rag.load_config(env_path=env_file)

    def test_top_k_out_of_range_rejected(self):
        tmp_dir = tempfile.mkdtemp()
        env_file = self._write_env(tmp_dir, DEFAULT_TOP_K="0")
        with patch.dict("os.environ", {}, clear=False):
            for k in ("GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIM",
                      "GEMINI_GENERATION_MODEL", "DEFAULT_TOP_K", "RAG_MAX_DISTANCE"):
                import os
                os.environ.pop(k, None)
            with self.assertRaises(rag.ConfigError):
                rag.load_config(env_path=env_file)

    def test_negative_max_distance_rejected(self):
        tmp_dir = tempfile.mkdtemp()
        env_file = self._write_env(tmp_dir, RAG_MAX_DISTANCE="-1")
        with patch.dict("os.environ", {}, clear=False):
            for k in ("GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIM",
                      "GEMINI_GENERATION_MODEL", "DEFAULT_TOP_K", "RAG_MAX_DISTANCE"):
                import os
                os.environ.pop(k, None)
            with self.assertRaises(rag.ConfigError):
                rag.load_config(env_path=env_file)


if __name__ == "__main__":
    unittest.main()
