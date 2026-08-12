# Buổi 07 — Hoàn thiện RAG Pipeline

Xem chi tiết đặc tả kỹ thuật tại [`SPEC_buoi_07.md`](./SPEC_buoi_07.md) và
hướng dẫn sử dụng đầy đủ tại [`README.md`](./README.md).

Thứ tự các thành phần đã xây dựng: loader/validator -> embedding + ChromaDB
index -> retrieval + confidence gate + citation -> giao diện Streamlit ->
kiểm thử tự động (`tests/test_rag.py`) -> README nghiệm thu.
