"""
Test load_advanced_config() validation + isolation (cwd-independent, không
tải model/không tạo resource khi import/status/test) — Buổi 08.
"""

import os
import tempfile
import unittest

from _common import BASE_DIR  # noqa: E402
import advanced_rag as adv  # noqa: E402
import rag  # noqa: E402


def _write_env(tmpdir, overrides=None):
    base = {
        "GEMINI_API_KEY": "",
        "GEMINI_EMBEDDING_MODEL": "gemini-embedding-2",
        "GEMINI_EMBEDDING_DIM": "768",
        "GEMINI_GENERATION_MODEL": "gemini-flash-lite-latest",
        "RAG_MAX_DISTANCE": "0.45",
        "DEFAULT_TOP_K": "5",
        "BM25_CANDIDATES": "20",
        "SEMANTIC_CANDIDATES": "20",
        "RRF_K": "60",
        "RRF_BM25_WEIGHT": "1.0",
        "RRF_SEMANTIC_WEIGHT": "1.0",
        "RERANK_CANDIDATES": "20",
        "FINAL_TOP_K": "5",
        "RERANKER_MODEL": "BAAI/bge-reranker-v2-m3",
        "RERANKER_MAX_LENGTH": "512",
        "RERANK_BATCH_SIZE": "4",
        "RERANK_MIN_SCORE": "0.50",
        "RERANK_DEVICE": "auto",
    }
    if overrides:
        base.update(overrides)
    path = os.path.join(tmpdir, ".env")
    with open(path, "w", encoding="utf-8") as f:
        for k, v in base.items():
            f.write(f"{k}={v}\n")
    return path


class TestConfigValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        # dọn sạch biến môi trường liên quan trước mỗi test để tránh rò rỉ
        # giữa các test (dotenv override=False chỉ set nếu chưa có).
        self._keys = [
            "GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIM",
            "GEMINI_GENERATION_MODEL", "RAG_MAX_DISTANCE", "DEFAULT_TOP_K",
            "BM25_CANDIDATES", "SEMANTIC_CANDIDATES", "RRF_K", "RRF_BM25_WEIGHT",
            "RRF_SEMANTIC_WEIGHT", "RERANK_CANDIDATES", "FINAL_TOP_K",
            "RERANKER_MODEL", "RERANKER_MAX_LENGTH", "RERANK_BATCH_SIZE",
            "RERANK_MIN_SCORE", "RERANK_DEVICE",
        ]
        self._saved = {k: os.environ.pop(k, None) for k in self._keys}

    def tearDown(self):
        for k in self._keys:
            os.environ.pop(k, None)
        for k, v in self._saved.items():
            if v is not None:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_120_valid_config_loads(self):
        env_path = _write_env(self.tmp.name)
        cfg = adv.load_advanced_config(env_path)
        self.assertEqual(cfg["bm25_candidates"], 20)
        self.assertEqual(cfg["rrf_k"], 60)
        self.assertEqual(cfg["final_top_k"], 5)

    def test_121_final_top_k_must_not_exceed_rerank_candidates(self):
        env_path = _write_env(self.tmp.name, {"FINAL_TOP_K": "50", "RERANK_CANDIDATES": "10"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)

    def test_122_rrf_weights_both_zero_rejected(self):
        env_path = _write_env(self.tmp.name, {"RRF_BM25_WEIGHT": "0", "RRF_SEMANTIC_WEIGHT": "0"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)

    def test_123_reranker_max_length_out_of_range(self):
        env_path = _write_env(self.tmp.name, {"RERANKER_MAX_LENGTH": "5"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)
        env_path2 = _write_env(self.tmp.name, {"RERANKER_MAX_LENGTH": "9999"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path2)

    def test_124_batch_size_out_of_range(self):
        env_path = _write_env(self.tmp.name, {"RERANK_BATCH_SIZE": "0"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)
        env_path2 = _write_env(self.tmp.name, {"RERANK_BATCH_SIZE": "65"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path2)

    def test_125_rerank_min_score_out_of_range(self):
        env_path = _write_env(self.tmp.name, {"RERANK_MIN_SCORE": "1.5"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)
        env_path2 = _write_env(self.tmp.name, {"RERANK_MIN_SCORE": "-0.1"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path2)

    def test_126_device_invalid_value_rejected(self):
        env_path = _write_env(self.tmp.name, {"RERANK_DEVICE": "tpu"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)

    def test_127_reranker_model_name_empty_rejected(self):
        env_path = _write_env(self.tmp.name, {"RERANKER_MODEL": ""})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)

    def test_128_candidate_counts_out_of_range(self):
        env_path = _write_env(self.tmp.name, {"BM25_CANDIDATES": "0"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path)
        env_path2 = _write_env(self.tmp.name, {"SEMANTIC_CANDIDATES": "101"})
        with self.assertRaises(rag.ConfigError):
            adv.load_advanced_config(env_path2)


class TestIsolation(unittest.TestCase):
    def test_129_config_independent_of_cwd(self):
        original_cwd = os.getcwd()
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            os.chdir(tmp.name)
            env_path = _write_env(tmp.name)
            cfg = adv.load_advanced_config(env_path)
            self.assertEqual(cfg["bm25_candidates"], 20)
        finally:
            os.chdir(original_cwd)
            tmp.cleanup()

    def test_130_status_does_not_create_resources(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            from tests._common import TEST_CONFIG  # noqa: F401
        except ImportError:
            from _common import TEST_CONFIG
        try:
            result = adv.status("hierarchical", config=TEST_CONFIG, storage_path=tmp.name)
            self.assertFalse(result["exists"])
            client = rag.get_chroma_client(tmp.name)
            name = rag.collection_name("hierarchical", TEST_CONFIG["embedding_model"], TEST_CONFIG["embedding_dim"])
            self.assertIsNone(rag.get_existing_collection(client, name))
        finally:
            tmp.cleanup()

    def test_131_no_model_loaded_on_import(self):
        import sys

        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)
        self.assertEqual(adv._RERANKER_CACHE, {})


if __name__ == "__main__":
    unittest.main()
