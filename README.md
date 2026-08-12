# RAG Foundation — Lab 1 (Buổi 05 → 09)

**Học viên:** Nguyễn Quang Thắng — nguyenquangthang.189@gmail.com
**Lớp:** PTDLNC/26 — Module 3: Vibe Coding & AI Chatbot (KTNB Agribank)

Lab 1 là một dự án nối tiếp: mỗi buổi kế thừa đầu ra của buổi trước.
Dữ liệu gốc là văn bản Thông tư được OCR ở Buổi 05, chảy xuyên suốt đến
Buổi 09.

## Tiến độ

| Buổi | Nội dung | Trạng thái | Thư mục |
|---|---|---|---|
| 05 | Lab 1 P1 — OCR (LlamaParse) & Chunking 3 chiến lược: fixed-size 507 / semantic 677 / hierarchical 31 chunk | Đã hoàn thành | [`buoi_05/`](./buoi_05) |
| 06 | Lab 1 P2 — RAG pipeline cơ bản: JSON chunks → PostgreSQL + ChromaDB → Gemini → Streamlit | Đã hoàn thành | [`buoi_06/`](./buoi_06) |
| 07 | Hoàn thiện pipeline: loader/validator → embedding + Chroma index → retrieval + confidence gate + citation → Streamlit (56 test) | Đã hoàn thành | [`buoi_07/`](./buoi_07) |
| 08 | Advanced RAG: BM25 + semantic → RRF fusion → cross-encoder reranker → 4 mode + compare → evaluate Recall@K/MRR@K/nDCG@K (86 test) | Đã hoàn thành | [`buoi_08/`](./buoi_08) |
| 09 | Multi-query retrieval + Parent-Child retrieval, cross-query RRF, 4 mode single/multi × flat/parent (113 test) | Đã hoàn thành | [`buoi_09/`](./buoi_09) |
| 10 | Mở rộng Knowledge Graph / Neo4j | Chưa thực hiện | — |

## Luồng dữ liệu xuyên suốt

```
Thông tư (PDF)
   └─ Buổi 05: OCR LlamaParse → chunking 3 chiến lược
        └─ output/chunks/*.json
             └─ Buổi 06: PostgreSQL (text) + ChromaDB (vector) → Gemini → Streamlit
                  └─ Buổi 07: confidence gate + citation + 56 test
                       └─ Buổi 08: BM25 + RRF + cross-encoder rerank + evaluate
                            └─ Buổi 09: multi-query + parent-child retrieval
```

## Cách chạy một buổi

```powershell
cd buoi_09                    # hoặc buoi_06 / buoi_07 / buoi_08
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # điền GEMINI_API_KEY của bạn vào .env
pytest tests/ -q              # chạy test (buổi 07, 08, 09)
streamlit run app.py          # chạy giao diện
```

Chi tiết từng bước xem `README.md` và `SPEC_buoi_XX.md` bên trong mỗi thư mục.

## Ghi chú kỹ thuật

- **Không commit `.env`.** File `.env` chứa `GEMINI_API_KEY` và
  `POSTGRES_PASSWORD` thật, đã được chặn trong `.gitignore`. Chỉ commit
  `.env.example`.
- **Không commit `.venv/`** (buoi_05/.venv ~1,5 GB) và `storage/chroma/`,
  `chroma_db/`, `.db` — đều sinh lại được bằng lệnh index/prepare.
- Buổi 06 hiện chỉ index chiến lược **hierarchical** (31/1215 chunk) do giới
  hạn quota Gemini free tier lúc debug. Pipeline đã chạy đúng end-to-end.
  Hai file `chunks_fixed_size.json` và `chunks_semantic.json` đang để tại
  `buoi_05/output/chunks/tam_thoi/`, có thể index bổ sung khi còn quota.
- `rag.py` / `advanced_rag.py` ở buổi sau là **bản sao nguyên vẹn** từ buổi
  trước để mỗi buổi chạy độc lập được — không phải code trùng lặp do lỗi.
- Mã nguồn gốc Buổi 05 (`ocr_thongtu.py`, `chunking.py`, `embedding.py`,
  `streamlit_app.py`) được viết tại project `agribank-lab1/`, đã sao chép vào
  `buoi_05/src/`. Các script này dùng đường dẫn tương đối `data/...` nên cần
  chạy tại thư mục có sẵn `data/` — xem `buoi_05/README.md`.
- File PDF gốc và bản OCR `thong_tu_markdown.md` không đưa lên repo; nội dung
  đã nằm trong các file chunk JSON tại `buoi_05/output/chunks/`.
