"""
app.py — Buổi 09: Streamlit dashboard cho Multi-query + Parent-Child Retrieval.

5 tab: Hỏi đáp | Query Fan-out | Parent-Child Explorer | So sánh Mode | Đánh giá.

Chỉ gọi hàm public trong rag.py / advanced_rag.py / hierarchical_rag.py /
evaluate.py — không lặp lại logic retrieval/fusion/rerank ở đây. Không tự
động index, không tự build hierarchy, không tự tải reranker/gọi Gemini khi
mở trang — mọi hành động cần người dùng bấm nút.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402
import advanced_rag as adv  # noqa: E402
import hierarchical_rag as hier  # noqa: E402
import evaluate as ev  # noqa: E402

st.set_page_config(page_title="Buổi 09 — Multi-query + Parent-Child Retrieval", layout="wide")


# --------------------------------------------------------------------------
# CONFIG (load 1 lần / session, không tự động index/build/tải model)
# --------------------------------------------------------------------------
@st.cache_resource
def _get_config():
    try:
        return hier.load_hier_config(), None
    except Exception as e:
        return None, str(e)


config, config_error = _get_config()

if "last_answer_result" not in st.session_state:
    st.session_state["last_answer_result"] = None
if "last_compare_result" not in st.session_state:
    st.session_state["last_compare_result"] = None
if "last_query_set" not in st.session_state:
    st.session_state["last_query_set"] = None


def _safe_status():
    if config is None:
        return None
    try:
        return adv.status("hierarchical", config=config)
    except Exception as e:
        st.error(f"Không lấy được status semantic: {rag._safe_error_message(e)}")
        return None


def _safe_hierarchy_status():
    try:
        return hier.hierarchy_status()
    except Exception as e:
        st.error(f"Không lấy được hierarchy status: {rag._safe_error_message(e)}")
        return None


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
st.sidebar.title("Buổi 09 — Multi-query + Parent-Child")

if config_error:
    st.sidebar.error(f"Lỗi cấu hình (.env): {config_error}")
    st.stop()

status_info = _safe_status()
hier_status = _safe_hierarchy_status()

st.sidebar.markdown("**Cấu hình Multi-query**")
st.sidebar.write(f"Số query mở rộng: {config['multi_query_count']}")
st.sidebar.write(f"MQ RRF k: {config['multi_query_rrf_k']}  "
                  f"(w_gốc={config['multi_query_original_weight']}, w_biến_thể={config['multi_query_variant_weight']})")
st.sidebar.write(f"Per-query candidates: {config['per_query_candidates']}")

st.sidebar.markdown("**Cấu hình Parent-Child**")
st.sidebar.write(f"Parent max chars: {config['parent_max_chars']}")
st.sidebar.write(f"Final parent top-k: {config['final_parent_top_k']}")
st.sidebar.write(f"Total context max chars: {config['total_context_max_chars']}")

if status_info is not None:
    st.sidebar.markdown("**Semantic collection (Buổi 08)**")
    st.sidebar.write(f"Tồn tại: {'Có' if status_info['exists'] else 'Chưa'} — số record: {status_info['count']}")

if hier_status is not None:
    st.sidebar.markdown("**Hierarchy store**")
    st.sidebar.write(f"Sẵn sàng: {'Có' if hier_status['ready'] else 'Chưa'} ({hier_status['reason']})")
    if hier_status["manifest"]:
        m = hier_status["manifest"]
        st.sidebar.write(f"Children: {m['child_count']}  Parents: {m['parent_count']}  Ambiguous: {m['ambiguous_child_count']}")

mode = st.sidebar.selectbox("Retrieval mode (cho tab Hỏi đáp)", list(hier.VALID_MODES),
                             index=list(hier.VALID_MODES).index("multi_parent"))

st.sidebar.markdown("---")
if st.sidebar.button("Chuẩn bị semantic index (prepare-semantic)"):
    if not config["has_api_key"]:
        st.sidebar.error("Thiếu GEMINI_API_KEY trong .env — không thể index.")
    else:
        with st.spinner("Đang tạo embedding + index vào ChromaDB..."):
            try:
                result = adv.prepare_semantic("hierarchical", reset=False, config=config)
                st.sidebar.success(f"Đã index {result['chunks_indexed']} chunk vào '{result['collection']}'.")
            except Exception as e:
                st.sidebar.error(f"Lỗi index: {rag._safe_error_message(e)}")

if st.sidebar.button("Build hierarchy (children/parents)"):
    with st.spinner("Đang phân giải Chương/Điều/Khoản và gom parent..."):
        try:
            result = hier.build_hierarchy(config=config)
            st.sidebar.success(f"Đã build {result['children_count']} child / {result['parents_count']} parent.")
        except Exception as e:
            st.sidebar.error(f"Lỗi build hierarchy: {rag._safe_error_message(e)}")

st.title("Multi-query Retrieval + Parent-Child Retrieval")
st.caption(
    "Khác Buổi 08: mở rộng câu hỏi thành nhiều biến thể (Q0 + Qn), hợp nhất "
    "xuyên-query bằng RRF, gom bằng chứng theo Chương/Điều (parent) rồi mới "
    "rerank. Không phải tư vấn pháp lý — đây là demo học tập kỹ thuật RAG."
)

tab_answer, tab_fanout, tab_explorer, tab_compare, tab_eval = st.tabs(
    ["Hỏi đáp", "Query Fan-out", "Parent-Child Explorer", "So sánh Mode", "Đánh giá"]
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
        elif mode in ("single_parent", "multi_parent") and not (hier_status and hier_status["ready"]):
            st.warning("Hierarchy store chưa sẵn sàng — hãy bấm 'Build hierarchy' ở sidebar trước.")
        else:
            spinner_msg = "Đang chạy pipeline (có thể tải reranker model lần đầu — chậm trên CPU)..."
            with st.spinner(spinner_msg):
                try:
                    result = hier.answer(question, mode=mode, strategy="hierarchical", config=config)
                    st.session_state["last_answer_result"] = result
                except Exception as e:
                    st.error(f"Lỗi khi chạy: {rag._safe_error_message(e)}")
                    st.session_state["last_answer_result"] = None

    result = st.session_state["last_answer_result"]
    if result is not None:
        status = result["status"]
        if status == "answered":
            st.success(f"Status: {status}  (mode={result['mode']})")
        elif status in ("reranker_unavailable", "hierarchy_not_ready"):
            st.error(f"Status: {status}")
        elif status in ("insufficient_evidence", "query_generation_unavailable", "multi_query_partial"):
            st.warning(f"Status: {status}")
        else:
            st.info(f"Status: {status}")

        if result["answer"]:
            st.markdown("**Câu trả lời:**")
            st.write(result["answer"])

        if result["warnings"]:
            st.warning("Cảnh báo: " + " | ".join(result["warnings"]))

        if result.get("query_set"):
            with st.expander("Query set đã dùng (Q0 + biến thể)"):
                for q in result["query_set"]["queries"]:
                    st.write(f"[{q['query_id']}] ({q['origin']}, {q['focus']}) {q['text']}")

        is_parent = result["mode"] in ("single_parent", "multi_parent")
        if is_parent and result["accepted_evidence"]:
            st.markdown("**Evidence (parent):**")
            for ev_item in result["accepted_evidence"]:
                tag = " ⚠️ ambiguous" if ev_item.get("ambiguous") else ""
                with st.expander(
                    f"[{ev_item['evidence_id']}]{tag} parent={ev_item['parent_id']} "
                    f"({ev_item['source']}, tr. {ev_item['page_start']}-{ev_item['page_end']})"
                ):
                    st.write(ev_item["text"])
                    st.json(
                        {
                            "structural_path": ev_item["structural_path"],
                            "anchor_child_id": ev_item["anchor_child_id"],
                            "supporting_child_ids": ev_item["supporting_child_ids"],
                            "parent_rerank_score": ev_item["parent_rerank_score"],
                            "warnings": ev_item["warnings"],
                        }
                    )
        elif not is_parent and result["accepted_evidence"]:
            st.markdown("**Evidence (child):**")
            for ev_item in result["accepted_evidence"]:
                with st.expander(
                    f"[{ev_item['evidence_id']}] chunk={ev_item['chunk_id']} "
                    f"({ev_item['source']}, tr. {ev_item['page_start']}-{ev_item['page_end']})"
                ):
                    st.write(ev_item["text"])
                    st.json({"rerank_score": ev_item["rerank_score"], "multi_query_rank": ev_item.get("multi_query_rank")})

        with st.expander("Trace"):
            st.json(result["trace"])


# --------------------------------------------------------------------------
# TAB 2 — QUERY FAN-OUT (ma trận query x child)
# --------------------------------------------------------------------------
with tab_fanout:
    st.write("Xem các biến thể câu hỏi được sinh ra và child nào được từng query tìm thấy.")
    fanout_question = st.text_input("Câu hỏi", key="fanout_question")
    if st.button("Sinh query + truy hồi", key="run_fanout"):
        if not fanout_question or not fanout_question.strip():
            st.warning("Nhập câu hỏi trước.")
        elif not status_info or not status_info["exists"]:
            st.warning("Semantic collection chưa tồn tại — hãy bấm 'Chuẩn bị semantic index' ở sidebar trước.")
        else:
            with st.spinner("Đang sinh query variants + chạy hybrid search từng query..."):
                try:
                    query_set = hier.build_query_set(fanout_question, config)
                    per_query_results, per_query_trace, failed = hier.per_query_retrieval(
                        query_set, "hierarchical", config,
                    )
                    fused = hier.cross_query_rrf(query_set, per_query_results, config)
                    st.session_state["last_query_set"] = {
                        "query_set": query_set, "per_query_results": per_query_results,
                        "per_query_trace": per_query_trace, "failed": failed, "fused": fused,
                    }
                except Exception as e:
                    st.error(f"Lỗi: {rag._safe_error_message(e)}")
                    st.session_state["last_query_set"] = None

    data = st.session_state["last_query_set"]
    if data is not None:
        st.markdown("**Query set:**")
        for q in data["query_set"]["queries"]:
            st.write(f"[{q['query_id']}] ({q['origin']}, {q['focus']}) {q['text']}")
        if data["query_set"]["warnings"]:
            st.warning(" | ".join(data["query_set"]["warnings"]))
        if data["failed"]:
            st.warning(f"{len(data['failed'])} query lỗi retrieval: " + ", ".join(f["query_id"] for f in data["failed"]))

        st.markdown("**Ma trận Query × Child (rank theo từng query, cross-query RRF rank sau cùng):**")
        rows = [
            {
                "child_id": e["child_id"],
                "multi_query_rank": e["multi_query_rank"],
                "rrf_score": round(e["multi_query_rrf_score"], 5),
                "support_query_count": e["support_query_count"],
                "support_queries": ", ".join(e["support_query_ids"]),
                **{qid: e["per_query_ranks"].get(qid, "-") for qid in data["per_query_results"].keys()},
            }
            for e in data["fused"]
        ]
        st.dataframe(rows, use_container_width=True)


# --------------------------------------------------------------------------
# TAB 3 — PARENT-CHILD EXPLORER
# --------------------------------------------------------------------------
with tab_explorer:
    st.write("Duyệt cây Parent → Child trong hierarchy store hiện tại (chỉ đọc).")
    if not (hier_status and hier_status["ready"]):
        st.info("Hierarchy store chưa sẵn sàng — hãy bấm 'Build hierarchy' ở sidebar trước.")
    else:
        try:
            store = hier.load_hierarchy_store()
        except Exception as e:
            store = None
            st.error(f"Lỗi đọc hierarchy store: {rag._safe_error_message(e)}")

        if store is not None:
            sources = sorted({p["source"] for p in store["parents"]})
            chosen_source = st.selectbox("Nguồn", sources)
            parents_in_source = [p for p in store["parents"] if p["source"] == chosen_source]
            for p in parents_in_source:
                warn_tag = " ⚠️" if p["warnings"] else ""
                with st.expander(
                    f"Parent {p['parent_id']}{warn_tag} — Chương {p['structural_path'].get('chapter')}, "
                    f"Điều {p['structural_path'].get('article')} — {len(p['child_ids'])} child, {p['char_count']} ký tự"
                ):
                    if p["warnings"]:
                        st.warning(" | ".join(p["warnings"]))
                    st.write(p["text"])
                    st.markdown("**Children:**")
                    for cid in p["child_ids"]:
                        c = store["children_by_id"].get(cid)
                        if c is None:
                            continue
                        amb_tag = " ⚠️ ambiguous" if c["ambiguous"] else ""
                        st.write(f"- `{cid}`{amb_tag} ({c['resolution_method']}): {c['text'][:120]}...")


# --------------------------------------------------------------------------
# TAB 4 — SO SÁNH MODE (retrieval-only, không generation)
# --------------------------------------------------------------------------
with tab_compare:
    compare_question = st.text_input("Câu hỏi (so sánh 4 mode)", key="compare_question")
    if st.button("So sánh", key="run_compare"):
        if not compare_question or not compare_question.strip():
            st.warning("Nhập câu hỏi trước khi so sánh.")
        elif not status_info or not status_info["exists"]:
            st.warning("Semantic collection chưa tồn tại — hãy bấm 'Chuẩn bị semantic index' ở sidebar trước.")
        else:
            with st.spinner("Đang chạy single_flat / multi_flat / single_parent / multi_parent (không sinh câu trả lời)..."):
                try:
                    cmp_result = hier.compare(compare_question, strategy="hierarchical", config=config)
                    st.session_state["last_compare_result"] = cmp_result
                except Exception as e:
                    st.error(f"Lỗi khi so sánh: {rag._safe_error_message(e)}")
                    st.session_state["last_compare_result"] = None

    cmp_result = st.session_state["last_compare_result"]
    if cmp_result is not None:
        rows = [
            {
                "mode": r["mode"],
                "status": r["status"],
                "unit": r["unit_type"],
                "final_evidence_ids": ", ".join(str(x) for x in r["final_evidence_ids"]),
                "retrieved_child_count": r["retrieved_child_count"],
                "expanded_parent_count": r["expanded_parent_count"],
                "context_chars": r["context_chars"],
                "latency_ms": round(r["latency_ms"], 1),
                "gen_api_calls": r["generation_api_calls"],
                "embed_api_calls": r["embedding_api_calls"],
            }
            for r in cmp_result["rows"]
        ]
        st.dataframe(rows, use_container_width=True)
        for r in cmp_result["rows"]:
            if r["warnings"]:
                st.caption(f"{r['mode']}: " + " | ".join(r["warnings"]))
        st.caption(
            "unit=child (single_flat/multi_flat) so context_chars/evidence trực tiếp với "
            "unit=parent (single_parent/multi_parent) — parent thường có context_chars lớn hơn "
            "vì gộp nhiều child, nhưng số evidence hiển thị (final_evidence_ids) có thể ít hơn."
        )


# --------------------------------------------------------------------------
# TAB 5 — ĐÁNH GIÁ (chỉ đọc report JSON có sẵn, không tự chạy hàng loạt)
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
            "`<PYTHON> rag_foundation/buoi_09/evaluate.py --strategy hierarchical --k 5` "
            "rồi bấm tải lại trang."
        )
    else:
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
                    "unit": m["unit_type"],
                    "recall@k": m["recall_at_k"],
                    "mrr@k": m["mrr_at_k"],
                    "ndcg@k": m["ndcg_at_k"],
                    "latency_mean_ms": m["latency_mean_ms"],
                    "n_questions_scored": m["n_questions_scored"],
                    "n_failures": m["n_failures"],
                }
            )
        st.dataframe(rows, use_container_width=True)
