"""
Helper dùng chung cho test suite Buổi 09 — không phải test tự chạy.

Không gọi Internet, không dùng API key thật, không tải reranker/model thật.
Kế thừa pattern dependency-injection đã dùng ở Buổi 08 (_common.py gốc).
"""

import hashlib
import json
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402
import advanced_rag as adv  # noqa: E402
import hierarchical_rag as hier  # noqa: E402

FIXTURE_PATH = BASE_DIR / "tests" / "fixtures" / "chunks_advanced_sample.json"
HIER_FIXTURE_PATH = BASE_DIR / "tests" / "fixtures" / "chunks_hierarchy_sample.json"

TEST_CONFIG = {
    "api_key": "test-fake-key",
    "has_api_key": True,
    "embedding_model": "gemini-embedding-2",
    "embedding_dim": 32,
    "generation_model": "gemini-flash-lite-latest",
    "default_top_k": 5,
    "max_distance": 0.45,
    "bm25_candidates": 20,
    "semantic_candidates": 20,
    "rrf_k": 60,
    "rrf_bm25_weight": 1.0,
    "rrf_semantic_weight": 1.0,
    "rerank_candidates": 20,
    "final_top_k": 5,
    "reranker_model": "BAAI/bge-reranker-v2-m3",
    "reranker_max_length": 512,
    "rerank_batch_size": 4,
    "rerank_min_score": 0.50,
    "rerank_device": "cpu",
    # --- Buổi 09 mở rộng ---
    "multi_query_count": 2,
    "multi_query_max_chars": 300,
    "multi_query_temperature": 0.0,
    "multi_query_original_weight": 1.0,
    "multi_query_variant_weight": 1.0,
    "multi_query_rrf_k": 60,
    "per_query_candidates": 10,
    "parent_max_chars": 220,
    "parent_score_child_limit": 3,
    "parent_rrf_k": 60,
    "parent_candidates": 10,
    "final_parent_top_k": 5,
    "total_context_max_chars": 4000,
}

NO_KEY_CONFIG = dict(TEST_CONFIG, api_key="", has_api_key=False)


def load_fixture_chunks(strategy=None):
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if strategy is None:
        return data
    return [c for c in data if c["strategy"] == strategy]


def load_hier_fixture_chunks():
    with open(HIER_FIXTURE_PATH, encoding="utf-8") as f:
        return json.load(f)


def doc_key(source, text):
    return f"title: {source} | text: {text}"


def query_key(question):
    return f"task: question answering | query: {question}"


def hash_embed_fn(texts, config):
    dim = config["embedding_dim"]
    out = []
    for t in texts:
        seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest(), 16) % (2**32)
        rnd = random.Random(seed)
        vec = [rnd.uniform(-1.0, 1.0) for _ in range(dim)]
        out.append(vec)
    return out


def make_lookup_embed_fn(mapping):
    def _fn(texts, config):
        out = []
        for t in texts:
            if t not in mapping:
                raise AssertionError(f"embed_fn mock: text không nằm trong mapping: {t!r}")
            out.append(mapping[t])
        return out

    return _fn


def fake_rerank_score_fn(scores_by_text, default=-10.0):
    def _fn(question, texts, config):
        return [scores_by_text.get(t, default) for t in texts]

    return _fn


def index_chunks_into_chroma(storage_path, chunks, strategy, config, embed_fn=None):
    embed_fn = embed_fn or hash_embed_fn
    texts = [doc_key(c["source"], c["text"]) for c in chunks]
    vectors = embed_fn(texts, config)

    client = rag.get_chroma_client(storage_path)
    name = rag.collection_name(strategy, config["embedding_model"], config["embedding_dim"])
    collection = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
        metadata={
            "strategy": strategy,
            "embedding_model": config["embedding_model"],
            "embedding_dim": config["embedding_dim"],
            "distance_metric": "cosine",
            "schema_version": rag.SCHEMA_VERSION,
        },
    )
    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "source": c["source"],
            "strategy": c["strategy"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "chunk_id": c["chunk_id"],
            "embedding_model": config["embedding_model"],
            "embedding_dim": config["embedding_dim"],
        }
        for c in chunks
    ]
    collection.upsert(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    return name


def build_hier_store(tmp_dir, chunks, config):
    """Build hierarchy store (children.json/parents.json/manifest.json) trực
    tiếp từ 1 list chunk đã có sẵn (không qua rag.load_chunks/file), dùng cho
    test parent-pipeline mà không cần ghi file chunk ra đĩa."""
    children = hier.resolve_hierarchy(chunks)
    parents = hier.build_parents(children, config)
    hdir = Path(tmp_dir)
    manifest = {
        "schema_version": hier.SCHEMA_VERSION,
        "input_fingerprint": "test-fingerprint",
        "strategy": "hierarchical",
        "config_identity": {"parent_max_chars": config["parent_max_chars"]},
        "child_count": len(children),
        "parent_count": len(parents),
        "ambiguous_child_count": sum(1 for c in children if c["ambiguous"]),
        "warning_count": sum(len(c["warnings"]) for c in children) + sum(len(p["warnings"]) for p in parents),
        "built_at": "test",
    }
    hier._atomic_write_json(hdir / "children.json", children)
    hier._atomic_write_json(hdir / "parents.json", parents)
    hier._atomic_write_json(hdir / "manifest.json", manifest)
    return hier.load_hierarchy_store(hierarchy_dir=hdir)


def fixed_query_generator_fn(variants):
    """query_generator_fn(question, n, config) -> list[dict] cố định, không
    gọi Gemini. `variants`: list[dict(text=.., focus=..)]."""

    def _fn(question, n, config):
        return list(variants)

    return _fn


def failing_query_generator_fn(exc=None):
    def _fn(question, n, config):
        raise (exc or RuntimeError("query generator lỗi giả lập"))

    return _fn
