# Buổi 08 — Advanced RAG: Hybrid Search và Reranking

Xem chi tiết đặc tả kỹ thuật tại [`SPEC_buoi_08.md`](./SPEC_buoi_08.md) và
hướng dẫn sử dụng đầy đủ tại [`README.md`](./README.md).

Thứ tự các thành phần đã xây dựng: bản sao baseline Buổi 07 (`rag.py`) ->
BM25 tokenizer/lexical retrieval -> semantic candidate stage -> RRF fusion
-> cross-encoder reranker (lazy-load) -> advanced answer pipeline (4 mode)
+ compare -> evaluate.py (Recall@K/MRR@K/nDCG@K) -> Streamlit dashboard (4
tab) -> kiểm thử tự động (`tests/`, 86 test case) -> README nghiệm thu.
