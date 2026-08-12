"""
advanced_rag.py — Buổi 09: bản snapshot Advanced RAG (Hybrid Search + Reranking),
nguồn gốc từ Buổi 08 (`rag_foundation/buoi_08/advanced_rag.py`, sao chép nguyên
vẹn, không sửa logic). Buổi 09 dùng lại các hàm này làm nền tảng cho tầng
Multi-query + Parent-Child mới trong `hierarchical_rag.py`.

Nâng cấp tầng retrieval của Buổi 07:

    Question -> tokenize -> BM25 lexical candidates ----+
                          -> Gemini semantic candidates -+-> RRF fusion
                                                              -> Cross-encoder reranker
                                                              -> Final evidence -> Gemini answer

Bốn retrieval mode: bm25 | semantic | hybrid | hybrid_rerank (mặc định).

Dùng lại loader/config/embedding/Chroma/generation/citation từ `rag.py`
(bản sao baseline của Buổi 07 trong cùng thư mục này). Không sửa Buổi 05-07.

Reranker (BAAI/bge-reranker-v2-m3, qua transformers+torch) chỉ được lazy-load
khi mode `hybrid_rerank` thực sự được gọi — không tải khi import, status hay
chạy test. Test dùng score_fn injectable để không cần tải model thật.

rerank_score KHÔNG phải xác suất đúng — chỉ là điểm cross-encoder đã chuẩn hoá
bằng sigmoid.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402  (bản sao baseline Buổi 07, cùng thư mục)

STORAGE_HF_DIR = BASE_DIR / "storage" / "huggingface"

VALID_MODES = ("bm25", "semantic", "hybrid", "hybrid_rerank")


class RerankerUnavailableError(Exception):
    """Reranker không tải được / lỗi khi chấm điểm — không được âm thầm dùng
    kết quả RRF thay thế và gọi đó là đã rerank."""


# --------------------------------------------------------------------------
# CONFIG (mở rộng config Buổi 07 với BM25 / RRF / reranker)
# --------------------------------------------------------------------------
def load_advanced_config(env_path=None):
    base = rag.load_config(env_path)

    def _get_int(name, lo, hi):
        raw = os.environ.get(name, "")
        try:
            v = int(str(raw).strip())
        except (TypeError, ValueError):
            raise rag.ConfigError(f"{name} phải là số nguyên.")
        if isinstance(int(str(raw).strip()), bool):
            raise rag.ConfigError(f"{name} phải là số nguyên.")
        if not (lo <= v <= hi):
            raise rag.ConfigError(f"{name} phải trong khoảng {lo}-{hi}.")
        return v

    def _get_float(name, lo, hi):
        raw = os.environ.get(name, "")
        try:
            v = float(str(raw).strip())
        except (TypeError, ValueError):
            raise rag.ConfigError(f"{name} phải là số thực.")
        if v < lo or v > hi:
            raise rag.ConfigError(f"{name} phải trong khoảng {lo}-{hi}.")
        return v

    bm25_candidates = _get_int("BM25_CANDIDATES", 1, 100)
    semantic_candidates_n = _get_int("SEMANTIC_CANDIDATES", 1, 100)
    rrf_k = _get_int("RRF_K", 1, 1_000_000)

    rrf_bm25_weight = _get_float("RRF_BM25_WEIGHT", 0.0, 1e9)
    rrf_semantic_weight = _get_float("RRF_SEMANTIC_WEIGHT", 0.0, 1e9)
    if rrf_bm25_weight == 0.0 and rrf_semantic_weight == 0.0:
        raise rag.ConfigError(
            "RRF_BM25_WEIGHT và RRF_SEMANTIC_WEIGHT không được đồng thời bằng 0."
        )

    rerank_candidates = _get_int("RERANK_CANDIDATES", 1, 100)
    final_top_k = _get_int("FINAL_TOP_K", 1, 100)
    if final_top_k > rerank_candidates:
        raise rag.ConfigError("FINAL_TOP_K phải <= RERANK_CANDIDATES.")

    reranker_model = (os.environ.get("RERANKER_MODEL", "") or "").strip()
    if not reranker_model:
        raise rag.ConfigError("RERANKER_MODEL rỗng hoặc chưa cấu hình.")

    reranker_max_length = _get_int("RERANKER_MAX_LENGTH", 64, 4096)
    rerank_batch_size = _get_int("RERANK_BATCH_SIZE", 1, 64)
    rerank_min_score = _get_float("RERANK_MIN_SCORE", 0.0, 1.0)

    rerank_device = (os.environ.get("RERANK_DEVICE", "") or "").strip().lower()
    if rerank_device not in ("auto", "cpu", "cuda"):
        raise rag.ConfigError("RERANK_DEVICE chỉ nhận auto/cpu/cuda.")

    cfg = dict(base)
    cfg.update(
        {
            "bm25_candidates": bm25_candidates,
            "semantic_candidates": semantic_candidates_n,
            "rrf_k": rrf_k,
            "rrf_bm25_weight": rrf_bm25_weight,
            "rrf_semantic_weight": rrf_semantic_weight,
            "rerank_candidates": rerank_candidates,
            "final_top_k": final_top_k,
            "reranker_model": reranker_model,
            "reranker_max_length": reranker_max_length,
            "rerank_batch_size": rerank_batch_size,
            "rerank_min_score": rerank_min_score,
            "rerank_device": rerank_device,
        }
    )
    return cfg


# --------------------------------------------------------------------------
# TOKENIZER (BM25 lexical, tiếng Việt pháp lý)
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_vi_legal(text):
    """NFC normalize -> casefold -> tách token Unicode (giữ chữ VN + số).

    Không stemming, không tự bỏ stopword. Dùng chung cho corpus và query.
    """
    if not isinstance(text, str):
        raise TypeError("tokenize_vi_legal: input phải là string.")
    normalized = unicodedata.normalize("NFC", text)
    folded = normalized.casefold()
    tokens = _TOKEN_RE.findall(folded)
    return [t for t in tokens if t.strip() != ""]


# --------------------------------------------------------------------------
# LOADER (dùng lại loader/validator Buổi 07 — không đọc JSON lần 2 kiểu riêng)
# --------------------------------------------------------------------------
def load_chunks_for_corpus(strategy, chunks_dir=None):
    input_dir = Path(chunks_dir) if chunks_dir is not None else rag.DEFAULT_CHUNKS_DIR
    return rag.load_chunks(input_dir, strategy)


# --------------------------------------------------------------------------
# BM25
# --------------------------------------------------------------------------
class BM25Corpus:
    """BM25 index in-memory (corpus workshop nhỏ, không pickle, không DB riêng)."""

    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi

        if not chunks:
            raise rag.RetrievalError("BM25Corpus: danh sách chunk rỗng.")
        self.chunks = chunks
        self._tokenized = [tokenize_vi_legal(c["text"]) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    def search(self, question, candidate_k):
        if not isinstance(question, str) or question.strip() == "":
            raise rag.RetrievalError("question (BM25) phải là string không rỗng.")
        q_tokens = tokenize_vi_legal(question)
        if not q_tokens:
            raise rag.RetrievalError(
                "question không có token hợp lệ nào sau khi tokenize."
            )
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k < 1:
            raise rag.RetrievalError("candidate_k (BM25) phải là integer dương.")

        corpus_size = len(self.chunks)
        k = min(candidate_k, corpus_size)
        scores = self._bm25.get_scores(q_tokens)
        order = sorted(
            range(corpus_size),
            key=lambda i: (-scores[i], self.chunks[i]["chunk_id"]),
        )
        top = order[:k]
        results = []
        for rank, idx in enumerate(top, start=1):
            c = self.chunks[idx]
            results.append(
                {
                    "chunk_id": c["chunk_id"],
                    "text": c["text"],
                    "source": c["source"],
                    "page_start": c["page_start"],
                    "page_end": c["page_end"],
                    "bm25_rank": rank,
                    "bm25_score": float(scores[idx]),
                }
            )
        return results


def bm25_search(question, chunks, candidate_k):
    return BM25Corpus(chunks).search(question, candidate_k)


# --------------------------------------------------------------------------
# SEMANTIC CANDIDATES (dùng loader/config/embedding/Chroma của rag.py)
# --------------------------------------------------------------------------
def semantic_candidates(
    question, candidate_k, strategy, config=None, storage_path=None, embed_fn=None
):
    config = config or load_advanced_config()
    if strategy not in rag.VALID_STRATEGIES:
        raise rag.RetrievalError(
            f"strategy '{strategy}' không hợp lệ (chỉ nhận {rag.VALID_STRATEGIES})."
        )
    if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k < 1:
        raise rag.RetrievalError("candidate_k (semantic) phải là integer dương.")
    if not isinstance(question, str) or question.strip() == "":
        raise rag.RetrievalError("question (semantic) phải là string không rỗng.")

    name = rag.collection_name(strategy, config["embedding_model"], config["embedding_dim"])
    client = rag.get_chroma_client(storage_path)
    collection = rag.get_existing_collection(client, name)
    if collection is None:
        raise rag.RetrievalError(
            f"Collection '{name}' chưa tồn tại — hãy chạy prepare-semantic trước."
        )
    count = collection.count()
    if count == 0:
        raise rag.RetrievalError(f"Collection '{name}' đang rỗng — hãy chạy prepare-semantic trước.")

    mismatches = rag.check_collection_metadata(collection, strategy, config)
    if mismatches:
        raise rag.RetrievalError(
            "Collection '" + name + "' có metadata không khớp cấu hình hiện tại: "
            + "; ".join(mismatches)
        )

    query_vector = rag.embed_query_text(question, config, embed_fn=embed_fn)
    n_results = min(candidate_k, count)
    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    results = []
    for rank, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), start=1):
        results.append(
            {
                "chunk_id": meta.get("chunk_id"),
                "text": doc,
                "source": meta.get("source"),
                "page_start": meta.get("page_start"),
                "page_end": meta.get("page_end"),
                "semantic_rank": rank,
                "semantic_distance": dist,
            }
        )
    return results


# --------------------------------------------------------------------------
# STATUS (read-only) + PREPARE-SEMANTIC (dùng lại rag.index)
# --------------------------------------------------------------------------
def status(strategy, config=None, storage_path=None, chunks_dir=None):
    config = config or load_advanced_config()
    base_status = rag.status(strategy, config=config, storage_path=storage_path)

    corpus_size = 0
    bm25_ready = False
    try:
        chunks, _ = load_chunks_for_corpus(strategy, chunks_dir=chunks_dir)
        corpus_size = len(chunks)
        bm25_ready = corpus_size > 0
    except Exception:
        bm25_ready = False

    reranker_cache_exists = STORAGE_HF_DIR.exists() and any(STORAGE_HF_DIR.iterdir())

    result = dict(base_status)
    result.update(
        {
            "corpus_size": corpus_size,
            "bm25_ready": bm25_ready,
            "reranker_model": config["reranker_model"],
            "reranker_cache_exists": bool(reranker_cache_exists),
        }
    )
    return result


def prepare_semantic(strategy, reset=False, config=None, storage_path=None, chunks_dir=None, embed_fn=None):
    """Index semantic collection của Buổi 08 (Chroma riêng, Gemini embedding thật)."""
    config = config or load_advanced_config()
    return rag.index(
        strategy,
        reset=reset,
        config=config,
        storage_path=storage_path,
        chunks_dir=chunks_dir,
        embed_fn=embed_fn,
    )


# --------------------------------------------------------------------------
# RRF FUSION
# --------------------------------------------------------------------------
def reciprocal_rank_fusion(bm25_results, semantic_results, rrf_k, bm25_weight, semantic_weight):
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
        raise rag.ConfigError("RRF_K phải là số nguyên > 0.")
    if bm25_weight < 0 or semantic_weight < 0:
        raise rag.ConfigError("RRF weight không được âm.")
    if bm25_weight == 0 and semantic_weight == 0:
        raise rag.ConfigError(
            "RRF_BM25_WEIGHT và RRF_SEMANTIC_WEIGHT không được đồng thời bằng 0."
        )

    by_id = {}

    def _get_or_init(cid, r):
        if cid not in by_id:
            by_id[cid] = {
                "chunk_id": cid,
                "text": r["text"],
                "source": r["source"],
                "page_start": r["page_start"],
                "page_end": r["page_end"],
                "bm25_rank": None,
                "bm25_score": None,
                "semantic_rank": None,
                "semantic_distance": None,
            }
        else:
            entry = by_id[cid]
            for field in ("source", "page_start", "page_end"):
                if entry[field] != r[field]:
                    raise rag.RetrievalError(
                        f"Metadata không nhất quán cho chunk_id '{cid}': field '{field}' "
                        f"lệch giữa BM25 candidate và semantic candidate."
                    )
        return by_id[cid]

    for r in bm25_results:
        entry = _get_or_init(r["chunk_id"], r)
        entry["bm25_rank"] = r["bm25_rank"]
        entry["bm25_score"] = r["bm25_score"]

    for r in semantic_results:
        entry = _get_or_init(r["chunk_id"], r)
        entry["semantic_rank"] = r["semantic_rank"]
        entry["semantic_distance"] = r["semantic_distance"]

    fused = []
    for cid, entry in by_id.items():
        score = 0.0
        matched_by = []
        if entry["bm25_rank"] is not None:
            score += bm25_weight / (rrf_k + entry["bm25_rank"])
            matched_by.append("bm25")
        if entry["semantic_rank"] is not None:
            score += semantic_weight / (rrf_k + entry["semantic_rank"])
            matched_by.append("semantic")
        entry["rrf_score"] = score
        entry["matched_by"] = matched_by
        fused.append(entry)

    INF = float("inf")

    def _best_rank(e):
        ranks = [r for r in (e["bm25_rank"], e["semantic_rank"]) if r is not None]
        return min(ranks) if ranks else INF

    fused.sort(
        key=lambda e: (
            -e["rrf_score"],
            _best_rank(e),
            e["semantic_rank"] if e["semantic_rank"] is not None else INF,
            e["bm25_rank"] if e["bm25_rank"] is not None else INF,
            e["chunk_id"],
        )
    )
    for i, e in enumerate(fused, start=1):
        e["fused_rank"] = i
    return fused


def hybrid_search(
    question, strategy, config=None, storage_path=None, chunks_dir=None, embed_fn=None, chunks=None
):
    config = config or load_advanced_config()
    if chunks is None:
        chunks, _ = load_chunks_for_corpus(strategy, chunks_dir=chunks_dir)

    t0 = time.perf_counter()
    bm25_corpus = BM25Corpus(chunks)
    bm25_results = bm25_corpus.search(question, config["bm25_candidates"])
    t1 = time.perf_counter()

    semantic_results = semantic_candidates(
        question, config["semantic_candidates"], strategy,
        config=config, storage_path=storage_path, embed_fn=embed_fn,
    )
    t2 = time.perf_counter()

    fused = reciprocal_rank_fusion(
        bm25_results, semantic_results, config["rrf_k"],
        config["rrf_bm25_weight"], config["rrf_semantic_weight"],
    )
    t3 = time.perf_counter()

    bm25_ids = {r["chunk_id"] for r in bm25_results}
    semantic_ids = {r["chunk_id"] for r in semantic_results}
    overlap = bm25_ids & semantic_ids

    trace = {
        "bm25_candidate_count": len(bm25_results),
        "semantic_candidate_count": len(semantic_results),
        "union_count": len(fused),
        "overlap_count": len(overlap),
        "fused_count": len(fused),
        "rrf_k": config["rrf_k"],
        "rrf_bm25_weight": config["rrf_bm25_weight"],
        "rrf_semantic_weight": config["rrf_semantic_weight"],
        "latency_ms": {
            "tokenize_bm25": (t1 - t0) * 1000.0,
            "semantic": (t2 - t1) * 1000.0,
            "fusion": (t3 - t2) * 1000.0,
        },
    }
    return {"fused": fused, "bm25_results": bm25_results, "semantic_results": semantic_results, "trace": trace}


# --------------------------------------------------------------------------
# CROSS-ENCODER RERANKER (lazy-load — không tải khi import/status/test)
# --------------------------------------------------------------------------
_RERANKER_CACHE = {}


def _sigmoid(x):
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def _load_reranker(model_name, device_setting, cache_dir):
    key = (model_name, device_setting)
    if key in _RERANKER_CACHE:
        return _RERANKER_CACHE[key]

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise RerankerUnavailableError(
            f"Thiếu package transformers/torch để chạy reranker: {e}"
        )

    if device_setting == "cuda":
        if not torch.cuda.is_available():
            raise RerankerUnavailableError(
                "RERANK_DEVICE=cuda nhưng CUDA không khả dụng trên máy này."
            )
        device = "cuda"
    elif device_setting == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"[reranker] Chuẩn bị tải model '{model_name}' lần đầu — model có thể lớn "
        f"và chạy chậm trên CPU. Cần Internet, dung lượng đĩa và RAM."
    )
    try:
        cache_dir_str = str(cache_dir)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir_str)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, cache_dir=cache_dir_str
        )
        model.eval()
        model.to(device)
    except Exception as e:
        raise RerankerUnavailableError(
            f"Không tải được reranker model '{model_name}': {rag._safe_error_message(e)}"
        )

    bundle = {"tokenizer": tokenizer, "model": model, "device": device, "model_name": model_name}
    _RERANKER_CACHE[key] = bundle
    return bundle


def _default_rerank_score_fn(question, texts, config):
    """Trả list[float] RAW LOGIT (chưa sigmoid) đúng thứ tự `texts`.

    Lazy-load model thật (BAAI/bge-reranker-v2-m3 mặc định) — chỉ được gọi
    khi mode hybrid_rerank thực sự chạy.
    """
    import torch

    bundle = _load_reranker(config["reranker_model"], config["rerank_device"], STORAGE_HF_DIR)
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]

    batch_size = config["rerank_batch_size"]
    max_length = config["reranker_max_length"]
    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            questions = [question] * len(batch_texts)
            enc = tokenizer(
                questions, batch_texts,
                padding=True, truncation=True, max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            logits = out.logits.view(-1).float()
            scores.extend(logits.tolist())
    return scores


def rerank(question, fused_candidates, config, score_fn=None):
    """Rerank tối đa min(RERANK_CANDIDATES, len(fused_candidates)) candidate
    đầu (theo fused_rank) bằng cross-encoder, trả về đúng FINAL_TOP_K sau cùng.

    `score_fn(question, texts, config) -> list[float]` (raw logits) là
    optional callable để test — không tải model thật khi được truyền vào.
    """
    if not isinstance(question, str) or question.strip() == "":
        raise rag.RetrievalError("question (rerank) phải là string không rỗng.")

    rerank_n = min(config["rerank_candidates"], len(fused_candidates))
    subset = fused_candidates[:rerank_n]
    if not subset:
        return []

    texts = [c["text"] for c in subset]
    fn = score_fn or _default_rerank_score_fn

    t0 = time.perf_counter()
    try:
        raw_scores = fn(question, texts, config)
    except RerankerUnavailableError:
        raise
    except Exception as e:
        raise RerankerUnavailableError(f"Reranker lỗi khi chấm điểm: {rag._safe_error_message(e)}")
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if not isinstance(raw_scores, list) or len(raw_scores) != len(subset):
        raise RerankerUnavailableError(
            "Reranker trả về số điểm không khớp số candidate đã gửi."
        )

    reranked = []
    for c, raw in zip(subset, raw_scores):
        entry = dict(c)
        entry["rerank_raw_score"] = float(raw)
        entry["rerank_score"] = _sigmoid(float(raw))
        entry["reranker_model"] = config["reranker_model"]
        reranked.append(entry)

    reranked.sort(key=lambda e: (-e["rerank_score"], e["fused_rank"], e["chunk_id"]))

    result = []
    for i, e in enumerate(reranked, start=1):
        e["rerank_rank"] = i
        e["rank_change"] = e["fused_rank"] - i
        e["rerank_latency_ms"] = latency_ms
        result.append(e)

    final_k = min(config["final_top_k"], len(result))
    return result[:final_k]


# --------------------------------------------------------------------------
# ADVANCED ANSWER PIPELINE (4 mode) + trace + citation (dùng lại rag.py)
# --------------------------------------------------------------------------
def _empty_trace():
    return {
        "bm25_candidates": 0,
        "semantic_candidates": 0,
        "overlap": 0,
        "union": 0,
        "reranked": 0,
        "accepted": 0,
        "generation_called": False,
        "latency_ms": {
            "bm25": 0.0,
            "semantic": 0.0,
            "fusion": 0.0,
            "rerank": 0.0,
            "generation": 0.0,
            "total": 0.0,
        },
    }


_EVIDENCE_EXTRA_FIELDS = (
    "bm25_rank", "bm25_score",
    "semantic_rank", "semantic_distance",
    "rrf_score", "fused_rank",
    "rerank_raw_score", "rerank_score",
    "rerank_rank", "rank_change",
)


def _make_evidence(evidence_id, base, accepted):
    ev = {
        "evidence_id": evidence_id,
        "chunk_id": base["chunk_id"],
        "text": base["text"],
        "source": base["source"],
        "page_start": base["page_start"],
        "page_end": base["page_end"],
        "accepted": bool(accepted),
    }
    for field in _EVIDENCE_EXTRA_FIELDS:
        ev[field] = base.get(field)
    return ev


def _merge_hybrid_trace(trace, hy_trace):
    trace["bm25_candidates"] = hy_trace["bm25_candidate_count"]
    trace["semantic_candidates"] = hy_trace["semantic_candidate_count"]
    trace["overlap"] = hy_trace["overlap_count"]
    trace["union"] = hy_trace["union_count"]
    trace["latency_ms"]["bm25"] = hy_trace["latency_ms"]["tokenize_bm25"]
    trace["latency_ms"]["semantic"] = hy_trace["latency_ms"]["semantic"]
    trace["latency_ms"]["fusion"] = hy_trace["latency_ms"]["fusion"]


def _evidence_semantic(question, strategy, config, storage_path, embed_fn, trace, final_k):
    t0 = time.perf_counter()
    sem = semantic_candidates(
        question, config["semantic_candidates"], strategy,
        config=config, storage_path=storage_path, embed_fn=embed_fn,
    )
    trace["latency_ms"]["semantic"] = (time.perf_counter() - t0) * 1000.0
    trace["semantic_candidates"] = len(sem)
    trace["union"] = len(sem)

    evidence = []
    for r in sem[:final_k]:
        accepted = r["semantic_distance"] <= config["max_distance"]
        evidence.append(_make_evidence(f"E{len(evidence) + 1}", r, accepted))
    return evidence


def _evidence_bm25(question, strategy, config, storage_path, embed_fn, chunks, trace, final_k):
    t0 = time.perf_counter()
    bm25_results = BM25Corpus(chunks).search(question, config["bm25_candidates"])
    trace["latency_ms"]["bm25"] = (time.perf_counter() - t0) * 1000.0
    trace["bm25_candidates"] = len(bm25_results)

    t0 = time.perf_counter()
    sem = semantic_candidates(
        question, config["semantic_candidates"], strategy,
        config=config, storage_path=storage_path, embed_fn=embed_fn,
    )
    trace["latency_ms"]["semantic"] = (time.perf_counter() - t0) * 1000.0
    trace["semantic_candidates"] = len(sem)
    sem_lookup = {r["chunk_id"]: r["semantic_distance"] for r in sem}

    bm25_ids = {r["chunk_id"] for r in bm25_results}
    trace["overlap"] = len(bm25_ids & set(sem_lookup.keys()))
    trace["union"] = len(bm25_ids | set(sem_lookup.keys()))

    evidence = []
    for r in bm25_results[:final_k]:
        dist = sem_lookup.get(r["chunk_id"])
        accepted = dist is not None and dist <= config["max_distance"]
        base = dict(r)
        base["semantic_distance"] = dist
        evidence.append(_make_evidence(f"E{len(evidence) + 1}", base, accepted))
    return evidence


def _evidence_hybrid(question, strategy, config, storage_path, chunks_dir, embed_fn, chunks, trace, final_k):
    hy = hybrid_search(
        question, strategy, config=config, storage_path=storage_path,
        chunks_dir=chunks_dir, embed_fn=embed_fn, chunks=chunks,
    )
    _merge_hybrid_trace(trace, hy["trace"])

    evidence = []
    for r in hy["fused"][:final_k]:
        dist = r.get("semantic_distance")
        accepted = dist is not None and dist <= config["max_distance"]
        evidence.append(_make_evidence(f"E{len(evidence) + 1}", r, accepted))
    return evidence


def _evidence_hybrid_rerank(
    question, strategy, config, storage_path, chunks_dir, embed_fn, chunks, rerank_score_fn, trace, final_k
):
    hy = hybrid_search(
        question, strategy, config=config, storage_path=storage_path,
        chunks_dir=chunks_dir, embed_fn=embed_fn, chunks=chunks,
    )
    _merge_hybrid_trace(trace, hy["trace"])

    t0 = time.perf_counter()
    reranked = rerank(question, hy["fused"], config, score_fn=rerank_score_fn)
    trace["latency_ms"]["rerank"] = (time.perf_counter() - t0) * 1000.0
    trace["reranked"] = min(config["rerank_candidates"], len(hy["fused"]))

    evidence = []
    for r in reranked:
        accepted = r["rerank_score"] >= config["rerank_min_score"]
        evidence.append(_make_evidence(f"E{len(evidence) + 1}", r, accepted))
    return evidence


def answer(
    question,
    mode="hybrid_rerank",
    strategy="hierarchical",
    config=None,
    storage_path=None,
    chunks_dir=None,
    embed_fn=None,
    generate_fn=None,
    rerank_score_fn=None,
    chunks=None,
):
    """Advanced RAG answer pipeline — đúng 1 mode trong 4, generation gọi tối đa 1 lần."""
    config = config or load_advanced_config()
    if mode not in VALID_MODES:
        raise rag.RetrievalError(f"mode '{mode}' không hợp lệ (chỉ nhận {VALID_MODES}).")
    if strategy not in rag.VALID_STRATEGIES:
        raise rag.RetrievalError(
            f"strategy '{strategy}' không hợp lệ (chỉ nhận {rag.VALID_STRATEGIES})."
        )
    if not isinstance(question, str) or question.strip() == "":
        raise rag.RetrievalError("question phải là string không rỗng.")

    t_total0 = time.perf_counter()
    trace = _empty_trace()
    final_k = config["final_top_k"]
    result = {
        "status": "insufficient_evidence",
        "mode": mode,
        "question": question,
        "answer": "",
        "evidence": [],
        "citations": [],
        "warnings": [],
        "trace": trace,
    }

    if chunks is None and mode in ("bm25", "hybrid", "hybrid_rerank"):
        chunks, _ = load_chunks_for_corpus(strategy, chunks_dir=chunks_dir)

    evidence = []
    try:
        if mode == "semantic":
            evidence = _evidence_semantic(question, strategy, config, storage_path, embed_fn, trace, final_k)
        elif mode == "bm25":
            evidence = _evidence_bm25(question, strategy, config, storage_path, embed_fn, chunks, trace, final_k)
        elif mode == "hybrid":
            evidence = _evidence_hybrid(
                question, strategy, config, storage_path, chunks_dir, embed_fn, chunks, trace, final_k
            )
        else:  # hybrid_rerank
            evidence = _evidence_hybrid_rerank(
                question, strategy, config, storage_path, chunks_dir, embed_fn, chunks,
                rerank_score_fn, trace, final_k,
            )
    except RerankerUnavailableError as e:
        result["status"] = "reranker_unavailable"
        result["warnings"] = [f"Reranker không khả dụng: {rag._safe_error_message(e)}"]
        trace["latency_ms"]["total"] = (time.perf_counter() - t_total0) * 1000.0
        return result

    result["evidence"] = evidence
    accepted_evidence = [e for e in evidence if e["accepted"]]
    trace["accepted"] = len(accepted_evidence)

    if not accepted_evidence:
        result["status"] = "insufficient_evidence"
        result["answer"] = "Không tìm thấy đủ thông tin liên quan trong tài liệu đã cung cấp."
        trace["latency_ms"]["total"] = (time.perf_counter() - t_total0) * 1000.0
        return result

    prompt = rag._build_prompt(question, accepted_evidence)
    generate_fn = generate_fn or rag.default_generate_fn
    trace["generation_called"] = True

    t0 = time.perf_counter()
    try:
        raw_answer = generate_fn(prompt, config)
    except Exception as e:
        trace["latency_ms"]["generation"] = (time.perf_counter() - t0) * 1000.0
        trace["latency_ms"]["total"] = (time.perf_counter() - t_total0) * 1000.0
        result["status"] = "retrieval_only"
        result["answer"] = "Đã truy xuất được nguồn nhưng chưa thể tạo câu trả lời tổng hợp."
        result["warnings"] = [f"Generation lỗi: {rag._safe_error_message(e)}"]
        return result
    trace["latency_ms"]["generation"] = (time.perf_counter() - t0) * 1000.0

    if not raw_answer or not raw_answer.strip():
        trace["latency_ms"]["total"] = (time.perf_counter() - t_total0) * 1000.0
        result["status"] = "retrieval_only"
        result["answer"] = "Đã truy xuất được nguồn nhưng chưa thể tạo câu trả lời tổng hợp."
        result["warnings"] = ["Generation trả về nội dung rỗng."]
        return result

    final_answer, citations, warnings = rag._extract_and_map_citations(raw_answer, accepted_evidence)
    trace["latency_ms"]["total"] = (time.perf_counter() - t_total0) * 1000.0
    result["status"] = "answered"
    result["answer"] = final_answer.strip()
    result["citations"] = citations
    result["warnings"] = warnings
    return result


# --------------------------------------------------------------------------
# COMPARE (4 mode retrieval song song, KHÔNG generation)
# --------------------------------------------------------------------------
def compare(
    question, strategy="hierarchical", config=None, storage_path=None,
    chunks_dir=None, embed_fn=None, rerank_score_fn=None, chunks=None,
):
    config = config or load_advanced_config()
    if strategy not in rag.VALID_STRATEGIES:
        raise rag.RetrievalError(
            f"strategy '{strategy}' không hợp lệ (chỉ nhận {rag.VALID_STRATEGIES})."
        )
    if not isinstance(question, str) or question.strip() == "":
        raise rag.RetrievalError("question phải là string không rỗng.")

    if chunks is None:
        chunks, _ = load_chunks_for_corpus(strategy, chunks_dir=chunks_dir)

    t0 = time.perf_counter()
    bm25_results = BM25Corpus(chunks).search(question, config["bm25_candidates"])
    t_bm25 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    sem_results = semantic_candidates(
        question, config["semantic_candidates"], strategy,
        config=config, storage_path=storage_path, embed_fn=embed_fn,
    )
    t_sem = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(
        bm25_results, sem_results, config["rrf_k"],
        config["rrf_bm25_weight"], config["rrf_semantic_weight"],
    )
    t_fusion = (time.perf_counter() - t0) * 1000.0

    reranker_status = "ok"
    t0 = time.perf_counter()
    try:
        reranked = rerank(question, fused, config, score_fn=rerank_score_fn)
    except RerankerUnavailableError:
        reranked = []
        reranker_status = "unavailable"
    t_rerank = (time.perf_counter() - t0) * 1000.0

    bm25_rank_by_id = {r["chunk_id"]: r["bm25_rank"] for r in bm25_results}
    sem_rank_by_id = {r["chunk_id"]: r["semantic_rank"] for r in sem_results}
    fused_rank_by_id = {r["chunk_id"]: r["fused_rank"] for r in fused}
    rerank_rank_by_id = {r["chunk_id"]: r["rerank_rank"] for r in reranked}

    all_ids = set(bm25_rank_by_id) | set(sem_rank_by_id) | set(fused_rank_by_id) | set(rerank_rank_by_id)
    rows = []
    for cid in all_ids:
        modes_present = []
        if cid in bm25_rank_by_id:
            modes_present.append("bm25")
        if cid in sem_rank_by_id:
            modes_present.append("semantic")
        if cid in fused_rank_by_id:
            modes_present.append("hybrid")
        if cid in rerank_rank_by_id:
            modes_present.append("hybrid_rerank")
        rank_change = None
        if cid in fused_rank_by_id and cid in rerank_rank_by_id:
            rank_change = fused_rank_by_id[cid] - rerank_rank_by_id[cid]
        rows.append(
            {
                "chunk_id": cid,
                "bm25_rank": bm25_rank_by_id.get(cid),
                "semantic_rank": sem_rank_by_id.get(cid),
                "fused_rank": fused_rank_by_id.get(cid),
                "rerank_rank": rerank_rank_by_id.get(cid),
                "rank_change": rank_change,
                "modes": modes_present,
            }
        )

    INF = float("inf")

    def _sort_key(row):
        for key in ("rerank_rank", "fused_rank", "semantic_rank", "bm25_rank"):
            if row[key] is not None:
                return (0, row[key])
        return (1, row["chunk_id"])

    rows.sort(key=_sort_key)

    return {
        "question": question,
        "strategy": strategy,
        "rows": rows,
        "reranker_status": reranker_status,
        "latency_ms": {"bm25": t_bm25, "semantic": t_sem, "fusion": t_fusion, "rerank": t_rerank},
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cmd_status(args):
    config = load_advanced_config()
    result = status(args.strategy, config=config)
    rows = [
        ["API key", "Có" if result["has_api_key"] else "Thiếu"],
        ["Embedding model", result["embedding_model"]],
        ["Embedding dim", result["embedding_dim"]],
        ["Strategy", result["strategy"]],
        ["Semantic collection", result["collection"]],
        ["Collection tồn tại", "Có" if result["exists"] else "Chưa"],
        ["Số record đã index", result["count"]],
        ["Corpus size (BM25)", result["corpus_size"]],
        ["BM25 ready", "Có" if result["bm25_ready"] else "Chưa"],
        ["Reranker model", result["reranker_model"]],
        ["Reranker cache", "Có" if result["reranker_cache_exists"] else "Chưa tải"],
    ]
    if result["metadata_mismatch"]:
        rows.append(["Cảnh báo mismatch", "; ".join(result["metadata_mismatch"])])
    rag._print_table(rows, ["Thành phần", "Giá trị"])


def _cmd_prepare_semantic(args):
    config = load_advanced_config()
    result = prepare_semantic(args.strategy, reset=args.reset, config=config)
    print(f"Collection: {result['collection']}")
    print(f"Strategy: {result['strategy']}  Reset: {result['reset']}")
    print(f"Chunks indexed: {result['chunks_indexed']}")
    print(f"Count trước: {result['count_before']}  ->  sau: {result['count_after']}")


def _cmd_bm25(args):
    config = load_advanced_config()
    chunks, _ = load_chunks_for_corpus(args.strategy)
    results = BM25Corpus(chunks).search(args.question, config["bm25_candidates"])
    rows = [
        [
            r["bm25_rank"], f"{r['bm25_score']:.4f}", r["source"],
            rag._render_page(r["page_start"], r["page_end"]), r["chunk_id"],
            r["text"][:60].replace("\n", " "),
        ]
        for r in results
    ]
    rag._print_table(rows, ["Rank", "Score", "Source", "Trang", "Chunk ID", "Preview"])


def _cmd_hybrid(args):
    config = load_advanced_config()
    hy = hybrid_search(args.question, args.strategy, config=config)
    rows = [
        [
            r["fused_rank"], f"{r['rrf_score']:.5f}",
            r["bm25_rank"] if r["bm25_rank"] is not None else "-",
            r["semantic_rank"] if r["semantic_rank"] is not None else "-",
            ",".join(r["matched_by"]), r["chunk_id"],
        ]
        for r in hy["fused"]
    ]
    rag._print_table(rows, ["Fused rank", "RRF score", "BM25 rank", "Semantic rank", "Matched by", "Chunk ID"])
    print("Trace:", hy["trace"])


def _cmd_rerank(args):
    config = load_advanced_config()
    hy = hybrid_search(args.question, args.strategy, config=config)
    reranked = rerank(args.question, hy["fused"], config)
    rows = [
        [r["rerank_rank"], f"{r['rerank_score']:.4f}", r["fused_rank"], r["rank_change"], r["chunk_id"]]
        for r in reranked
    ]
    rag._print_table(rows, ["Rerank rank", "Rerank score", "Fused rank", "Rank change", "Chunk ID"])


def _cmd_compare(args):
    config = load_advanced_config()
    result = compare(args.question, args.strategy, config=config)
    rows = [
        [
            r["chunk_id"],
            r["bm25_rank"] if r["bm25_rank"] is not None else "-",
            r["semantic_rank"] if r["semantic_rank"] is not None else "-",
            r["fused_rank"] if r["fused_rank"] is not None else "-",
            r["rerank_rank"] if r["rerank_rank"] is not None else "-",
            r["rank_change"] if r["rank_change"] is not None else "-",
            ",".join(r["modes"]),
        ]
        for r in result["rows"]
    ]
    rag._print_table(rows, ["Chunk ID", "BM25", "Semantic", "Fused", "Rerank", "Rank change", "Modes"])
    print("Reranker status:", result["reranker_status"])
    print("Latency (ms):", result["latency_ms"])


def _cmd_query(args):
    config = load_advanced_config()
    result = answer(args.question, mode=args.mode, strategy=args.strategy, config=config)
    print(f"Status: {result['status']}  Mode: {result['mode']}")
    print("Answer:")
    print(result["answer"])
    print()
    print("Evidence:")
    for ev in result["evidence"]:
        mark = "ĐẠT" if ev["accepted"] else "không đạt"
        print(
            f"  [{ev['evidence_id']}] ({mark}) chunk={ev['chunk_id']} "
            f"bm25_rank={ev['bm25_rank']} semantic_rank={ev['semantic_rank']} "
            f"fused_rank={ev['fused_rank']} rerank_rank={ev['rerank_rank']} "
            f"rerank_score={ev['rerank_score']}"
        )
    if result["warnings"]:
        print("Warnings:", result["warnings"])
    print("Trace:", result["trace"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Advanced RAG Buổi 08 (Hybrid Search + Reranking)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--strategy", default="hierarchical")
    p_status.set_defaults(func=_cmd_status)

    p_prep = sub.add_parser("prepare-semantic")
    p_prep.add_argument("--strategy", default="hierarchical")
    p_prep.add_argument("--reset", action="store_true")
    p_prep.set_defaults(func=_cmd_prepare_semantic)

    p_bm25 = sub.add_parser("bm25")
    p_bm25.add_argument("--strategy", default="hierarchical")
    p_bm25.add_argument("--question", required=True)
    p_bm25.set_defaults(func=_cmd_bm25)

    p_hybrid = sub.add_parser("hybrid")
    p_hybrid.add_argument("--strategy", default="hierarchical")
    p_hybrid.add_argument("--question", required=True)
    p_hybrid.set_defaults(func=_cmd_hybrid)

    p_rerank = sub.add_parser("rerank")
    p_rerank.add_argument("--strategy", default="hierarchical")
    p_rerank.add_argument("--question", required=True)
    p_rerank.set_defaults(func=_cmd_rerank)

    p_compare = sub.add_parser("compare")
    p_compare.add_argument("--strategy", default="hierarchical")
    p_compare.add_argument("--question", required=True)
    p_compare.set_defaults(func=_cmd_compare)

    p_query = sub.add_parser("query")
    p_query.add_argument("--strategy", default="hierarchical")
    p_query.add_argument("--mode", default="hybrid_rerank", choices=list(VALID_MODES))
    p_query.add_argument("--question", required=True)
    p_query.set_defaults(func=_cmd_query)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
