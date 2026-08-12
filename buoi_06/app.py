import streamlit as st
import os
import sys

# Ensure RAG/rag_foundation/buoi_06 is in Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import rag


# Configure Streamlit page layout
st.set_page_config(page_title="RAG Workshop - Buổi 06", layout="wide")

st.title("RAG Foundation - Buổi 06 Demo")

# Load current DB statistics
try:
    stats = rag.status()
except Exception:
    stats = {
        "db_type": "unknown",
        "chroma_type": "unknown",
        "document_count": 0,
        "chunk_count": 0
    }

api_key = os.environ.get("GEMINI_API_KEY")
has_api_key = bool(api_key and api_key.strip())

# Sidebar Configuration
st.sidebar.header("Hệ Thống & Trạng Thế")

if stats.get("db_type") == "postgres":
    st.sidebar.success("PostgreSQL: Đang kết nối")
else:
    st.sidebar.warning("PostgreSQL: Ngắt kết nối (Đang dùng SQLite cục bộ)")

if stats.get("chroma_type") == "server":
    st.sidebar.success("ChromaDB: Server (localhost:8000)")
else:
    st.sidebar.info("ChromaDB: Embedded Local (storage/chroma/)")

if has_api_key:
    st.sidebar.success("Gemini API Key: Đã cấu hình")
else:
    st.sidebar.error("Gemini API Key: Thiếu trong .env")

st.sidebar.markdown("---")
st.sidebar.subheader("Thống kê dữ liệu:")
st.sidebar.write(f"- Số lượng tài liệu (Docs): **{stats.get('document_count', 0)}**")
st.sidebar.write(f"- Số lượng Chunk: **{stats.get('chunk_count', 0)}**")

# Main Area Layout
col_left, col_right = st.columns([2, 3])

with col_left:
    st.header("1. Nạp Dữ Liệu (Indexing)")
    st.write("Đọc các file JSON trong thư mục output của Buổi 05, sinh vector embedding và lưu trữ vào các database.")
    
    if not has_api_key:
        st.warning("⚠️ Vui lòng cấu hình GEMINI_API_KEY trong file `.env` trước khi Index dữ liệu.")
        st.button("Index Dữ Liệu", disabled=True)
    else:
        if st.button("Index Dữ Liệu"):
            with st.spinner("Đang thực hiện phân tích và lưu trữ dữ liệu..."):
                try:
                    rag.index()
                    st.success("🎉 Nạp dữ liệu thành công!")
                    st.rerun()
                except Exception as e:
                    import traceback
                    tb_str = traceback.format_exc()
                    print("--- ERROR INDEXING ---")
                    print(tb_str)
                    st.error(f"Lỗi khi index dữ liệu: {str(e)}")
                    st.code(tb_str)


with col_right:
    st.header("2. Truy vấn & Trả lời (RAG)")
    
    question = st.text_input("Nhập câu hỏi của bạn:", placeholder="Ví dụ: Đối tượng được giám sát là gì?")
    k_val = st.slider("Số lượng tài liệu tham khảo (Top-k Chunks):", min_value=1, max_value=10, value=3)
    
    if st.button("Gửi câu hỏi"):
        if not question.strip():
            st.warning("Vui lòng điền câu hỏi.")
        else:
            with st.spinner("Đang xử lý câu hỏi..."):
                try:
                    result = rag.ask(question, k=k_val)
                    
                    # Display Answer
                    st.subheader("💡 Câu trả lời:")
                    st.write(result.get("answer", ""))
                    
                    # Display retrieved reference chunks
                    st.subheader("📄 Tài liệu tham khảo:")
                    sources = result.get("sources", [])
                    if not sources:
                        st.info("Không tìm thấy dữ liệu liên quan.")
                    else:
                        for idx, src in enumerate(sources, 1):
                            title = f"Chunk {idx}: {src.get('source')} (Trang {src.get('page_start', 'N/A')}) - {src.get('strategy', 'N/A')}"
                            with st.expander(title):
                                st.write(src.get("text", ""))
                except Exception as e:
                    import traceback
                    tb_str = traceback.format_exc()
                    print("--- ERROR SEARCHING ---")
                    print(tb_str)
                    st.error(f"Đã xảy ra lỗi khi tìm kiếm: {str(e)}")
                    st.code(tb_str)

