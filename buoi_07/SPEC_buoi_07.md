# SPEC_buoi_07.md — Agent Specification

## Workspace
- Vùng được đọc: `rag_foundation/buoi_05/output/chunks/`, `rag_foundation/buoi_05/.venv/`,
  `rag_foundation/buoi_06/`, `rag_foundation/buoi_07/`.
- Vùng được ghi: chỉ `rag_foundation/buoi_07/`.
- Không sửa Buổi 05 và Buổi 06.

## Python
- Dùng `.venv` của Buổi 05 (`rag_foundation/buoi_05/.venv/`).
- Không tạo virtual environment mới.

## Input
- JSON chunk trong `buoi_05/output/chunks/`.
- Buổi 05 là nguồn dữ liệu đã chuẩn bị sẵn (black box).
- Không OCR, không parse PDF, không chunk lại.

## Packages
- Chỉ dùng: `streamlit`, `google-genai`, `chromadb`, `python-dotenv`.
- Thư viện chuẩn: `argparse`, `hashlib`, `json`, `math`, `os`, `pathlib`, `re`,
  `tempfile`, `unittest`, `unittest.mock`.
- Không dùng LangChain, LlamaIndex, framework RAG khác, PostgreSQL, OCR/PDF
  parser, reranker, hybrid search, agent framework, pytest.

## Pipeline
validate -> embedding -> Chroma persistent -> retrieval -> confidence gate ->
generation -> citation -> Streamlit -> unittest offline.

## Data Contract
Mỗi chunk bắt buộc có: `chunk_id`, `strategy`, `source`, `page_start`,
`page_end`, `text`.

## Index Contract
- Một strategy trong một collection.
- Tên collection phân biệt strategy + embedding model + embedding dimension
  (`nhnn-<strategy>-<dimension>-<model_hash>`).
- Dùng embedding Gemini thật, không dùng vector giả (zero/random/hash/local
  fallback).
- Chặn NaN, Infinity, boolean, zero vector trước khi upsert.
- Chroma dùng `configuration={"hnsw": {"space": "cosine"}}` và
  `embedding_function=None`.
- Index idempotent (dùng `upsert` theo `chunk_id`).
- `status` là thao tác read-only, không tạo collection, không gọi Gemini.
- Toàn bộ embedding phải được tạo và validate xong trước khi reset/upsert.

## Retrieval Contract
- Trả evidence thật kèm `distance` từ Chroma.
- Chỉ evidence đạt `RAG_MAX_DISTANCE` mới được đưa vào generation.
- Evidence yếu (không đạt ngưỡng) thì không gọi generation —
  `status = insufficient_evidence`.

## Citation Contract
- Citation lấy từ metadata thật trong Chroma, không tin dữ liệu do LLM tự tạo.
- `result` luôn có đủ `citations` và `warnings`; nhãn không hợp lệ (vd `[E99]`)
  bị loại khỏi answer và ghi cảnh báo, không tạo citation giả.

## Security
- Không in API key, không hard-code secret, không in raw `.env`, không commit
  `.env`, không đưa secret vào exception/báo cáo.

## Testing
- `unittest` (không dùng pytest), mock embedding/generation, temporary
  storage, không gọi Internet/API key thật.

## Coding Style
- Ít file, ít class, ít function; không kiến trúc nhiều tầng phức tạp.
