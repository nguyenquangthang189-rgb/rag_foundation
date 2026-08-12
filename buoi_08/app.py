"""
app.py — Buổi 08: Streamlit dashboard cho Advanced RAG (Hybrid Search + Reranking).

4 tab: Hỏi đáp Advanced RAG | So sánh Retrieval | Pipeline Trace | Đánh giá.

Chỉ gọi các hàm public trong rag.py / advanced_rag.py / evaluate.py — không
lặp lại logic retrieval/rerank/fusion trong file này. Không tự động index,
không tự tải reranker, không tự gọi Gemini khi mở trang — mọi hành động cần
người dùng bấm nút.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402
import advanced_rag as adv  # noqa: E402
import evaluate as ev  # noqa: E402

st.set_page_config(page_title="Buổi 08 — Advanced RAG (Hybrid + Rerank)", layout="wide")


# --------------------------------------------------------------------------
# CONFIG (load 1 lần / session, không tự động index hay tải model)
# --------------------------------------------------------------------------
@st.cache_resource
def _get_config():
    try:
        return adv.load_advanced_config(), None
    except Exception as e:
        return None, str(e)


config, config_error = _get_config()

if "strategy" not in st.session_state:
    st.session_state["strategy"] = "hierarchical"
if "last_answer_result" not in st.session_state:
    st.session_state["last_answer_result"] = None
if "last_compare_result" not in st.session_state:
    st.session_state["last_compare_result"] = None


@st.cache_resource(show_spinner=False)
def _get_bm25_corpus(strategy):
    chunks, _ = adv.load_chunks_for_corpus(strategy)
    return adv.BM25Corpus(chunks), chunks


def _safe_status(strategy):
    if config is None:
        return None
    try:
        return adv.status(strategy, config=config)
    except Exception as e:
        st.error(f"Không lấy được status: {rag._safe_error_message(e)}")
        return None


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
st.sidebar.title("Buổi 08 — Advanced RAG")

if config_error:
    st.sidebar.error(f"Lỗi cấu hình (.env): {config_error}")
    st.stop()

strategy = st.sidebar.selectbox(
    "Strategy", list(rag.VALID_STRATEGIES),
    index=list(rag.VALID_STRATEGIES).index(st.session_state["strategy"]),
)
st.session_state["strategy"] = strategy

status_info = _safe_status(strategy)

st.sidebar.markdown("**Cấu hình hiện tại**")
st.sidebar.write(f"API key: {'Có' if config['has_api_key'] else 'Thiếu'}")
st.sidebar.write(f"Final top-k: {config['final_top_k']}")
st.sidebar.write(f"BM25 candidates: {config['bm25_candidates']}")
st.sidebar.write(f"Semantic candidates: {config['semantic_candidates']}")
st.sidebar.write(f"RRF k: {config['rrf_k']}  (w_bm25={config['rrf_bm25_weight']}, w_sem={config['rrf_semantic_weight']})")
st.sidebar.write(f"Rerank candidates: {config['rerank_candidates']}")
st.sidebar.write(f"Rerank min score: {config['rerank_min_score']}")
st.sidebar.write(f"Reranker model: {config['reranker_model']}")
st.sidebar.write(f"Reranker device: {config['rerank_device']}")

if status_info is not None:
    st.sidebar.markdown("**Semantic collection**")
    st.sidebar.write(f"Collection: `{status_info['collection']}`")
    st.sidebar.write(f"Tồn tại: {'Có' if status_info['exists'] else 'Chưa'}  —  Số record: {status_info['count']}")
    st.sidebar.write(f"Corpus (BM25) size: {status_info['corpus_size']}")
    st.sidebar.write(f"Reranker cache: {'Đã tải' if status_info['reranker_cache_exists'] else 'Chưa tải'}")
    if status_info["metadata_mismatch"]:
        st.sidebar.warning("Metadata mismatch: " + "; ".join(status_info["metadata_mismatch"]))

mode = st.sidebar.selectbox("Retrieval mode (cho tab Hỏi đáp)", list(adv.VALID_MODES),
                             index=list(adv.VALID_MODES).index("hybrid_rerank"))

st.sidebar.markdown("---")
if st.sidebar.button("Chuẩn bị semantic index (prepare-semantic)"):
    if not config["has_api_key"]:
        st.sidebar.error("Thiếu GEMINI_API_KEY trong .env — không thể index.")
    else:
        with st.spinner("Đang tạo embedding + index vào ChromaDB (Buổi 08)..."):
            try:
                result = adv.prepare_semantic(strategy, reset=False, config=config)
                st.sidebar.success(f"Đã index {result['chunks_indexed']} chunk vào '{result['collection']}'.")
                _get_bm25_corpus.clear()
            except Exception as e:
                st.sidebar.error(f"Lỗi index: {rag._safe_error_message(e)}")

st.title("Advanced RAG — Hybrid Search (BM25 + Semantic) + Cross-encoder Reranking")
st.caption(
    "Khác Buổi 07: có thêm lexical retrieval (BM25), hợp nhất bằng RRF, và "
    "rerank lại bằng cross-encoder trước khi sinh câu trả lời. Không phải tư "
    "vấn pháp lý — đây là demo học tập kỹ thuật RAG."
)

tab_answer, tab_compare, tab_trace, tab_eval = st.tabs(
    ["Hỏi đáp Advanced RAG", "So sánh Retrieval", "Pipeline Trace", "Đánh giá"]
)


# --------------------------------------------------------------------------
# TAB 1 — HỎI ĐÁP
# --------------------------------------------------------------------------
with tab_answer:
    question = st.text_input("Câu hỏi", key="answer_question")
    if st.button("Chạy", key="run_answer"):
        if not question or not question.strip():
            st.warning("Nhập câu hỏi trước khi chạy.")
        elif not status_info or not status_info["exists"]:
            st.warning("Semantic collection chưa tồn tại — hãy bấm 'Chuẩn bị semantic index' ở sidebar trước.")
        else:
            spinner_msg = "Đang chạy pipeline..."
            if mode == "hybrid_rerank":
                spinner_msg = "Đang chạy pipeline (có thể tải reranker model lần đầu — chậm trên CPU)..."
            with st.spinner(spinner_msg):
                try:
                    result = adv.answer(question, mode=mode, strategy=strategy, config=config)
                    st.session_state["last_answer_result"] = result
                except Exception as e:
                    st.error(f"Lỗi khi chạy: {rag._safe_error_message(e)}")
                    st.session_state["last_answer_result"] = None

    result = st.session_state["last_answer_result"]
    if result is not None:
        status = result["status"]
        if status == "answered":
            st.success(f"Status: {status}  (mode={result['mode']})")
        elif status == "reranker_unavailable":
            st.error(
                "Status: reranker_unavailable — reranker chưa tải được hoặc lỗi khi chấm điểm. "
                "Hãy thử lại (model sẽ tự tải lần đầu, cần Internet/disk/RAM) hoặc chọn mode khác."
            )
        elif status == "insufficient_evidence":
            st.warning(f"Status: {status}")
        else:
            st.info(f"Status: {status}")

        if result["answer"]:
            st.markdown("**Câu trả lời:**")
            st.write(result["answer"])

        if result["warnings"]:
            st.warning("Cảnh báo: " + " | ".join(result["warnings"]))

        if result["evidence"]:
            st.markdown("**Evidence:**")
            for ev_item in result["evidence"]:
                mark = "✅ ĐẠT" if ev_item["accepted"] else "⛔ không đạt"
                with st.expander(
                    f"[{ev_item['evidence_id']}] {mark} — chunk={ev_item['chunk_id']} "
                    f"({ev_item['source']}, tr. {ev_item['page_start']}-{ev_item['page_end']})"
                ):
                    st.write(ev_item["text"])
                    st.json(
                        {
                            "bm25_rank": ev_item["bm25_rank"], "bm25_score": ev_item["bm25_score"],
                            "semantic_rank": ev_item["semantic_rank"], "semantic_distance": ev_item["semantic_distance"],
                            "rrf_score": ev_item["rrf_score"], "fused_rank": ev_item["fused_rank"],
                            "rerank_raw_score": ev_item["rerank_raw_score"], "rerank_score": ev_item["rerank_score"],
                            "rerank_rank": ev_item["rerank_rank"], "rank_change": ev_item["rank_change"],
                        }
                    )


# --------------------------------------------------------------------------
# TAB 2 — SO SÁNH RETRIEVAL (không generation)
# --------------------------------------------------------------------------
with tab_compare:
    compare_question = st.text_input("Câu hỏi (so sánh 4 mode)", key="compare_question")
    if st.button("So sánh", key="run_compare"):
        if not compare_question or not compare_question.strip():
            st.warning("Nhập câu hỏi trước khi so sánh.")
        elif not status_info or not status_info["exists"]:
            st.warning("Semantic collection chưa tồn tại — hãy bấm 'Chuẩn bị semantic index' ở sidebar trước.")
        else:
            with st.spinner("Đang chạy BM25 / Semantic / Hybrid / Hybrid+Rerank (không sinh câu trả lời)..."):
                try:
                    cmp_result = adv.compare(compare_question, strategy=strategy, config=config)
                    st.session_state["last_compare_result"] = cmp_result
                except Exception as e:
                    st.error(f"Lỗi khi so sánh: {rag._safe_error_message(e)}")
                    st.session_state["last_compare_result"] = None

    cmp_result = st.session_state["last_compare_result"]
    if cmp_result is not None:
        st.write(f"Reranker status: **{cmp_result['reranker_status']}**")
        st.write(
            f"Latency (ms) — BM25: {cmp_result['latency_ms']['bm25']:.1f}, "
            f"Semantic: {cmp_result['latency_ms']['semantic']:.1f}, "
            f"Fusion: {cmp_result['latency_ms']['fusion']:.1f}, "
            f"Rerank: {cmp_result['latency_ms']['rerank']:.1f}"
        )
        table = [
            {
                "chunk_id": r["chunk_id"],
                "bm25_rank": r["bm25_rank"] if r["bm25_rank"] is not None else "-",
                "semantic_rank": r["semantic_rank"] if r["semantic_rank"] is not None else "-",
                "fused_rank": r["fused_rank"] if r["fused_rank"] is not None else "-",
                "rerank_rank": r["rerank_rank"] if r["rerank_rank"] is not None else "-",
                "rank_change": r["rank_change"] if r["rank_change"] is not None else "-",
                "modes": ", ".join(r["modes"]),
            }
            for r in cmp_result["rows"]
        ]
        st.dataframe(table, use_container_width=True)
        st.caption(
            "BM25 score cao hơn tốt hơn · cosine distance thấp hơn tốt hơn · "
            "RRF/rerank score cao hơn tốt hơn · rerank score KHÔNG phải xác suất."
        )


# --------------------------------------------------------------------------
# TAB 3 — PIPELINE TRACE (từ kết quả tab Hỏi đáp gần nhất)
# --------------------------------------------------------------------------
with tab_trace:
    result = st.session_state["last_answer_result"]
    if result is None:
        st.info("Chạy 1 câu hỏi ở tab 'Hỏi đáp Advanced RAG' trước để xem trace.")
    else:
        trace = result["trace"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("BM25 candidates", trace["bm25_candidates"])
        c2.metric("Semantic candidates", trace["semantic_candidates"])
        c3.metric("Union / Overlap", f"{trace['union']} / {trace['overlap']}")
        c4.metric("Reranked", trace["reranked"])
        c5.metric("Accepted", trace["accepted"])

        st.markdown("**Latency từng tầng (ms):**")
        st.json(trace["latency_ms"])
        st.write(f"Generation được gọi: {'Có' if trace['generation_called'] else 'Không'}")
        st.caption(
            "BM25 score cao hơn tốt hơn · cosine distance thấp hơn tốt hơn · "
            "RRF/rerank score cao hơn tốt hơn · rerank score KHÔNG phải xác suất đúng."
        )


# --------------------------------------------------------------------------
# TAB 4 — ĐÁNH GIÁ (chỉ đọc report JSON có sẵn, không tự chạy API hàng loạt)
# --------------------------------------------------------------------------
with tab_eval:
    st.write(
        "Tab này chỉ đọc report JSON đã được tạo sẵn bằng lệnh CLI "
        "`evaluate.py` — không tự động chạy đánh giá hàng loạt khi mở trang."
    )
    reports_dir = BASE_DIR / "reports"
    report_files = sorted(reports_dir.glob("eval_report_*.json"), reverse=True) if reports_dir.exists() else []

    if not report_files:
        st.info(
            "Chưa có report nào. Chạy: "
            "`<PYTHON> rag_foundation/buoi_08/evaluate.py --strategy hierarchical --k 5` "
            "rồi bấm tải lại trang."
        )
    else:
        import json

        chosen = st.selectbox("Chọn report", [f.name for f in report_files])
        chosen_path = reports_dir / chosen
        with open(chosen_path, encoding="utf-8") as f:
            report = json.load(f)

        if report.get("needs_human_review_warning"):
            st.warning(
                "Gold labels trong eval/questions.json còn needs_human_review=true — "
                "chưa được chuyên gia duyệt. KHÔNG dùng report này để tuyên bố mode "
                "nào 'thắng' chính thức."
            )

        st.write(f"Strategy: {report['strategy']}  —  k={report['k']}  —  {report['timestamp']}")

        rows = []
        for mode_name, m in report["results"].items():
            rows.append(
                {
                    "mode": mode_name,
                    "recall@k": m["recall_at_k"],
                    "mrr@k": m["mrr_at_k"],
                    "ndcg@k": m["ndcg_at_k"],
                    "latency_mean_ms": m["latency_mean_ms"],
                    "latency_p50_ms": m["latency_p50_ms"],
                    "n_questions_scored": m["n_questions_scored"],
                    "n_failures": m["n_failures"],
                }
            )
        st.dataframe(rows, use_container_width=True)
