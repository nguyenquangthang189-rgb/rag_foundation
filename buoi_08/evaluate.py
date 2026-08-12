"""
evaluate.py — Buổi 08: đánh giá retrieval bằng Recall@K, MRR@K, nDCG@K.

Dùng chung corpus/strategy/query/k cho mọi mode (bm25/semantic/hybrid/
hybrid_rerank) để so sánh công bằng. Không gọi generation. Gold label trong
`eval/questions.json` có thể còn `needs_human_review=true` — report phải nêu
cảnh báo và không tuyên bố mode chiến thắng chính thức khi đó.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402
import advanced_rag as adv  # noqa: E402

DEFAULT_QUESTIONS_PATH = BASE_DIR / "eval" / "questions.json"
DEFAULT_REPORTS_DIR = BASE_DIR / "reports"
MODES = ("bm25", "semantic", "hybrid", "hybrid_rerank")
REQUIRED_Q_FIELDS = ("query_id", "question", "relevant_chunk_ids", "scope")


def load_questions(path=None):
    path = Path(path) if path is not None else DEFAULT_QUESTIONS_PATH
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("eval questions phải là list không rỗng.")
    for q in data:
        for field in REQUIRED_Q_FIELDS:
            if field not in q:
                raise ValueError(f"Câu hỏi thiếu field bắt buộc '{field}': {q}")
    return data


# --------------------------------------------------------------------------
# METRICS (binary relevance) — công thức có thể kiểm tra bằng tay
# --------------------------------------------------------------------------
def recall_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None
    top = ranked_ids[:k]
    hit = len(set(top) & set(relevant_ids))
    return hit / len(relevant_ids)


def mrr_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None
    top = ranked_ids[:k]
    for i, cid in enumerate(top, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


def dcg_at_k(ranked_ids, relevant_ids, k):
    top = ranked_ids[:k]
    dcg = 0.0
    for i, cid in enumerate(top, start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(i + 1)
    return dcg


def ndcg_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None
    dcg = dcg_at_k(ranked_ids, relevant_ids, k)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


# --------------------------------------------------------------------------
# RANKING PER MODE (chỉ retrieval/rerank, không generation)
# --------------------------------------------------------------------------
def _ranked_ids_for_mode(
    mode, question, strategy, config, chunks, storage_path=None,
    embed_fn=None, rerank_score_fn=None, chunks_dir=None,
):
    if mode == "bm25":
        results = adv.BM25Corpus(chunks).search(question, config["bm25_candidates"])
        return [r["chunk_id"] for r in results]
    if mode == "semantic":
        results = adv.semantic_candidates(
            question, config["semantic_candidates"], strategy,
            config=config, storage_path=storage_path, embed_fn=embed_fn,
        )
        return [r["chunk_id"] for r in results]
    if mode in ("hybrid", "hybrid_rerank"):
        hy = adv.hybrid_search(
            question, strategy, config=config, storage_path=storage_path,
            chunks_dir=chunks_dir, embed_fn=embed_fn, chunks=chunks,
        )
        if mode == "hybrid":
            return [r["chunk_id"] for r in hy["fused"]]
        reranked = adv.rerank(question, hy["fused"], config, score_fn=rerank_score_fn)
        return [r["chunk_id"] for r in reranked]
    raise ValueError(f"mode '{mode}' không hợp lệ.")


def _mean(vals):
    return sum(vals) / len(vals) if vals else None


def _p50(vals):
    if not vals:
        return None
    s = sorted(vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def evaluate(
    questions, modes, strategy, k, config=None, storage_path=None, chunks_dir=None,
    embed_fn=None, rerank_score_fn=None, chunks=None,
):
    config = config or adv.load_advanced_config()
    if chunks is None:
        chunks, _ = adv.load_chunks_for_corpus(strategy, chunks_dir=chunks_dir)

    needs_review_warning = any(bool(q.get("needs_human_review")) for q in questions)

    per_mode = {}
    for mode in modes:
        recalls, mrrs, ndcgs, latencies = [], [], [], []
        failures = []
        for q in questions:
            qid = q["query_id"]
            question_text = q["question"]
            relevant = q.get("relevant_chunk_ids", [])
            t0 = time.perf_counter()
            try:
                ranked_ids = _ranked_ids_for_mode(
                    mode, question_text, strategy, config, chunks,
                    storage_path=storage_path, embed_fn=embed_fn,
                    rerank_score_fn=rerank_score_fn, chunks_dir=chunks_dir,
                )
            except Exception as e:
                failures.append({"query_id": qid, "error": rag._safe_error_message(e)})
                continue
            latency = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency)
            if relevant:
                recalls.append(recall_at_k(ranked_ids, relevant, k))
                mrrs.append(mrr_at_k(ranked_ids, relevant, k))
                ndcgs.append(ndcg_at_k(ranked_ids, relevant, k))

        per_mode[mode] = {
            "recall_at_k": _mean(recalls),
            "mrr_at_k": _mean(mrrs),
            "ndcg_at_k": _mean(ndcgs),
            "latency_mean_ms": _mean(latencies),
            "latency_p50_ms": _p50(latencies),
            "n_questions_scored": len(recalls),
            "n_questions_run": len(latencies),
            "n_failures": len(failures),
            "failures": failures,
        }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "k": k,
        "embedding_model": config["embedding_model"],
        "embedding_dim": config["embedding_dim"],
        "reranker_model": config["reranker_model"],
        "modes": list(modes),
        "results": per_mode,
        "needs_human_review_warning": needs_review_warning,
        "n_questions_total": len(questions),
    }
    return report


def save_report(report, reports_dir=None):
    reports_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = report["timestamp"].replace(":", "-")
    path = reports_dir / f"eval_report_{ts}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate Advanced RAG retrieval (offline metrics)")
    parser.add_argument("--strategy", default="hierarchical")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--questions", default=None)
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"mode '{m}' không hợp lệ (chỉ nhận {MODES}).")

    questions = load_questions(args.questions)
    report = evaluate(questions, modes, args.strategy, args.k)
    path = save_report(report)
    print(f"Report saved: {path}")
    if report["needs_human_review_warning"]:
        print(
            "CẢNH BÁO: gold labels trong eval/questions.json còn "
            "needs_human_review=true — chưa được chuyên gia duyệt, "
            "KHÔNG dùng kết quả này để tuyên bố mode nào 'thắng' chính thức."
        )
    print(json.dumps(report["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
