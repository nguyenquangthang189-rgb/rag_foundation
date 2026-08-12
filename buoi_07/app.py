"""
app.py — Giao diện Streamlit cho Buổi 07.

Chỉ gọi các hàm public trong rag.py (status/index/ask). Không viết lại logic
RAG ở đây, không tạo duplicate loader/embedding/retrieval.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import rag  # noqa: E402

st.set_page_config(page_title="RAG Buổi 07", layout="wide")
st.title("RAG Foundation — Buổi 07: Pipeline hoàn thiện")

# --------------------------------------------------------------------------
# CONFIG (đọc 1 lần, không lộ API key)
# --------------------------------------------------------------------------
try:
    config = rag.load_config()
    config_error = None
except rag.ConfigError as e:
    config = None
    config_error = str(e)

if config_error:
    st.error(f"Lỗi cấu hình: {config_error}. Kiểm tra file .env.")
    st.stop()

# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Trạng thái hệ thống")
    st.write(f"API key: {'Có' if config['has_api_key'] else 'Thiếu'}")
    st.write(f"Embedding model: `{config['embedding_model']}`")
    st.write(f"Embedding dimension: {config['embedding_dim']}")
    st.write(f"Generation model: `{config['generation_model']}`")
    st.write(f"RAG_MAX_DISTANCE: {config['max_distance']}")

    st.divider()
    strategy = st.selectbox(
        "Chiến lược chunking (strategy)",
        options=["hierarchical", "semantic", "fixed-size"],
        index=0,
    )
    top_k = st.slider("Top-k", min_value=1, max_value=10, value=min(config["default_top_k"], 10))

    st.divider()
    try:
        st_result = rag.status(strategy, config=config)
        st.write(f"Collection: `{st_result['collection']}`")
        st.write(f"Tồn tại: {'Có' if st_result['exists'] else 'Chưa'}")
        st.write(f"Số chunk: {st_result['count']}")
        if st_result["metadata_mismatch"]:
            st.warning("Metadata collection không khớp cấu hình hiện tại:\n" + "\n".join(st_result["metadata_mismatch"]))
    except Exception as e:
        st.warning(f"Không lấy được trạng thái collection: {e}")
        st_result = None

# --------------------------------------------------------------------------
# INDEX AREA
# --------------------------------------------------------------------------
st.header("1. Index dữ liệu")
reset_flag = st.checkbox("Reset collection trước khi index", value=False)

if st.button("Index dữ liệu"):
    if not config["has_api_key"]:
        st.error("Thiếu GEMINI_API_KEY — hãy điền key thật vào file .env trước khi index.")
    else:
        with st.spinner("Đang tạo embedding và index vào ChromaDB..."):
            try:
                result = rag.index(strategy, reset=reset_flag, config=config)
                st.session_state["last_index_result"] = result
                st.success(
                    f"Index xong: {result['chunks_indexed']} chunk "
                    f"({result['count_before']} -> {result['count_after']} record trong collection)."
                )
                if result["empty_text_skipped"]:
                    st.info(f"Đã bỏ qua {result['empty_text_skipped']} chunk có text rỗng.")
            except Exception as e:
                st.error(f"Lỗi khi index: {e}")

if "last_index_result" in st.session_state:
    r = st.session_state["last_index_result"]
    st.caption(
        f"Lần index gần nhất — strategy: {r['strategy']}, collection: {r['collection']}, "
        f"chunks_indexed: {r['chunks_indexed']}"
    )

st.divider()

# --------------------------------------------------------------------------
# QUESTION AREA
# --------------------------------------------------------------------------
st.header("2. Hỏi đáp (RAG)")
question = st.text_area("Nhập câu hỏi của bạn", placeholder="Ví dụ: Cơ cấu lại thời hạn trả nợ được quy định như thế nào?")

collection_ready = bool(st_result and st_result["exists"] and st_result["count"] > 0)

if st.button("Gửi câu hỏi"):
    if not question or not question.strip():
        st.warning("Vui lòng nhập câu hỏi.")
    elif not config["has_api_key"]:
        st.error("Thiếu GEMINI_API_KEY — hãy điền key thật vào file .env.")
    elif not collection_ready:
        st.warning("Collection chưa có dữ liệu — hãy index dữ liệu trước ở mục 1.")
    else:
        with st.spinner("Đang truy xuất và tổng hợp câu trả lời..."):
            try:
                result = rag.ask(question, top_k=top_k, strategy=strategy, config=config)
                st.session_state["last_ask_result"] = result
            except Exception as e:
                st.error(f"Lỗi khi hỏi đáp: {e}")

# --------------------------------------------------------------------------
# ANSWER
# --------------------------------------------------------------------------
if "last_ask_result" in st.session_state:
    result = st.session_state["last_ask_result"]

    status_label = {
        "answered": "✅ Đã trả lời",
        "insufficient_evidence": "⚠️ Không đủ thông tin",
        "retrieval_only": "ℹ️ Chỉ truy xuất được nguồn (chưa tổng hợp được câu trả lời)",
    }.get(result["status"], result["status"])
    st.subheader(status_label)

    if result["status"] == "insufficient_evidence":
        st.info(result["answer"])
    elif result["status"] == "retrieval_only":
        st.warning(result["answer"])
    else:
        st.write(result["answer"])

    if result["warnings"]:
        for w in result["warnings"]:
            st.caption(f"⚠ {w}")

    if result["citations"]:
        st.markdown("**Trích dẫn:**")
        for c in result["citations"]:
            st.caption(c["display"])

    st.markdown("### Nguồn tham khảo")
    if not result["evidence"]:
        st.write("Chưa có evidence.")
    else:
        for ev in result["evidence"]:
            page = f"tr. {ev['page_start']}" if ev["page_start"] == ev["page_end"] else f"tr. {ev['page_start']}-{ev['page_end']}"
            mark = "✅ đạt" if ev["accepted"] else "✗ không đạt ngưỡng"
            with st.expander(f"{ev['source']} – {page} – {ev['chunk_id']} ({mark})"):
                st.write(f"evidence_id: {ev['evidence_id']}")
                st.write(f"source: {ev['source']}")
                st.write(f"page: {page}")
                st.write(f"chunk_id: {ev['chunk_id']}")
                st.write(f"distance: {ev['distance']:.4f} (thấp hơn thường liên quan hơn, không phải xác suất)")
                st.write(f"accepted: {ev['accepted']}")
                st.text(ev["text"])

st.divider()
st.caption(
    "Lưu ý: đây là demo học tập, không phải tư vấn pháp lý. Threshold cần hiệu chỉnh; "
    "retrieval có thể bỏ sót thông tin."
)
