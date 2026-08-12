"""
Helper dùng chung cho test suite Buổi 08 — không phải test tự chạy.

Không gọi Internet, không dùng API key thật, không tải reranker thật.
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

FIXTURE_PATH = BASE_DIR / "tests" / "fixtures" / "chunks_advanced_sample.json"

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
}

NO_KEY_CONFIG = dict(TEST_CONFIG, api_key="", has_api_key=False)


def load_fixture_chunks(strategy=None):
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if strategy is None:
        return data
    return [c for c in data if c["strategy"] == strategy]


def doc_key(source, text):
    return f"title: {source} | text: {text}"


def query_key(question):
    return f"task: question answering | query: {question}"


def hash_embed_fn(texts, config):
    """Embedding mock: deterministic theo nội dung text, hợp lệ, không phụ
    thuộc thứ tự gọi."""
    dim = config["embedding_dim"]
    out = []
    for t in texts:
        seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest(), 16) % (2**32)
        rnd = random.Random(seed)
        vec = [rnd.uniform(-1.0, 1.0) for _ in range(dim)]
        out.append(vec)
    return out


def make_lookup_embed_fn(mapping):
    """Embedding mock trả đúng vector định trước theo text input (kiểm soát
    thứ tự retrieval trong test)."""

    def _fn(texts, config):
        out = []
        for t in texts:
            if t not in mapping:
                raise AssertionError(f"embed_fn mock: text không nằm trong mapping: {t!r}")
            out.append(mapping[t])
        return out

    return _fn


def fake_rerank_score_fn(scores_by_chunk_id, default=-10.0):
    """Trả về score_fn(question, texts, config) -> list[float] (raw logit)
    dùng chunk text để tra map (test tự set text -> chunk_id trước đó, ở đây
    ta tra theo chunk_id được truyền kèm qua closure của candidate list)."""

    def _fn(question, texts, config):
        return [scores_by_chunk_id.get(t, default) for t in texts]

    return _fn


def index_chunks_into_chroma(storage_path, chunks, strategy, config, embed_fn=None):
    """Upsert thẳng danh sách chunk (đã có sẵn, không đọc file) vào 1 Chroma
    tạm — dùng cho test semantic/hybrid/rerank cần collection thật với mock
    embedding, không phụ thuộc chunks_dir/rag.load_chunks."""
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
