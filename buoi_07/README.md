# Buổi 07 — Hoàn thiện RAG Pipeline

## 1. Mục tiêu

Hoàn thiện pipeline RAG: đọc chunk JSON của Buổi 05 → validate → tạo embedding
Gemini thật → lưu ChromaDB persistent → truy vấn semantic top-k → áp dụng
confidence gate (ngưỡng distance) → Gemini tổng hợp câu trả lời có căn cứ →
map trích dẫn (citation) từ metadata thật → hiển thị trên Streamlit → kiểm thử
tự động offline.

## 2. Quan hệ với Buổi 05 và Buổi 06

- **Buổi 05** là nguồn dữ liệu (black box): OCR + 3 chiến lược chunking, xuất
  JSON tại `rag_foundation/buoi_05/output/chunks/`. Buổi 07 chỉ đọc, không sửa.
- **Buổi 06** là bản demo RAG cơ bản (index/ask/status + Streamlit đơn giản).
  Buổi 07 không sửa Buổi 06, mà xây một pipeline **mới, chặt chẽ hơn** trong
  thư mục riêng `buoi_07/`: có validator đầy đủ, confidence gate, citation
  contract rõ ràng, và bộ test tự động.

## 3. Sơ đồ pipeline

```
Chunks JSON (Buổi 05)
  -> load_chunks() + validate_chunk()   (loader/validator)
  -> embed_documents()                   (Gemini embedding thật)
  -> ChromaDB PersistentClient (cosine, embedding_function=None)
  -> ask(question): embed_query_text() -> collection.query() -> evidence
  -> confidence gate (RAG_MAX_DISTANCE): chỉ evidence "accepted" vào prompt
  -> default_generate_fn() (Gemini) -> answer có [E1][E2]...
  -> _extract_and_map_citations(): map label -> metadata thật -> citations
  -> Streamlit hiển thị answer + evidence + citation
```

## 4. Cấu trúc thư mục

```
rag_foundation/buoi_07/
├── SPEC_buoi_07.md
├── buoi_07.md
├── rag.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── tests/
│   ├── __init__.py
│   ├── test_rag.py
│   └── fixtures/
│       └── chunks_sample.json
└── storage/
    └── .gitkeep   (storage/chroma/ được tạo khi index, đã gitignore)
```

## 5. Điều kiện đầu vào

- Đã hoàn thành Buổi 05 (có `rag_foundation/buoi_05/output/chunks/*.json` và
  `.venv/` hoạt động).
- Terminal đứng tại thư mục gốc `RAG` (thư mục chứa trực tiếp
  `rag_foundation/`) khi chạy các lệnh tương đối bên dưới — hoặc dùng đường
  dẫn tuyệt đối tương ứng trên máy bạn.

## 6. Dùng `.venv` của Buổi 05

Buổi 07 **không tạo virtual environment mới** — dùng chung `.venv` đã có ở
Buổi 05:

- Windows: `rag_foundation/buoi_05/.venv/Scripts/python.exe`
- Linux/macOS: `rag_foundation/buoi_05/.venv/bin/python`

## 7. Cài requirements

```powershell
rag_foundation\buoi_05\.venv\Scripts\python.exe -m pip install -r rag_foundation\buoi_07\requirements.txt
```

## 8. Tạo `.env` từ `.env.example`

```powershell
Copy-Item rag_foundation\buoi_07\.env.example rag_foundation\buoi_07\.env
```

Sau đó mở `.env` và điền `GEMINI_API_KEY` thật (lấy tại aistudio.google.com).

## 9. Giải thích từng biến môi trường

| Biến | Ý nghĩa |
|---|---|
| `GEMINI_API_KEY` | API key Gemini — để trống thì validate/status vẫn chạy, index/query sẽ báo lỗi rõ ràng. |
| `GEMINI_EMBEDDING_MODEL` | Model dùng để tạo embedding (mặc định `gemini-embedding-2`). |
| `GEMINI_EMBEDDING_DIM` | Số chiều vector embedding (128–3072), phải khớp giữa lúc index và lúc query. |
| `GEMINI_GENERATION_MODEL` | Model sinh câu trả lời. Đã dùng alias cập nhật liên tục `gemini-flash-lite-latest` thay vì tên phiên bản cố định, vì các tên phiên bản cố định (vd `gemini-2.5-flash-lite`) có thể bị Google ngừng hỗ trợ theo thời gian — bài học rút ra từ Buổi 06. |
| `DEFAULT_TOP_K` | Số evidence truy xuất mặc định (1–20). |
| `RAG_MAX_DISTANCE` | Ngưỡng cosine distance để chấp nhận 1 evidence vào phần sinh câu trả lời — **ngưỡng demo, cần hiệu chỉnh**, không phải độ tin cậy tuyệt đối. |

## 10-15. Các lệnh CLI

Thay `<PYTHON>` bằng đường dẫn interpreter Buổi 05 đúng hệ điều hành.

```powershell
# Validate (kiểm tra + thống kê dữ liệu, không cần API key)
<PYTHON> rag_foundation\buoi_07\rag.py validate --strategy hierarchical

# Status (read-only, không tạo collection, không gọi Gemini)
<PYTHON> rag_foundation\buoi_07\rag.py status --strategy hierarchical

# Index (cần API key thật)
<PYTHON> rag_foundation\buoi_07\rag.py index --strategy hierarchical

# Reset đúng collection đích rồi index lại
<PYTHON> rag_foundation\buoi_07\rag.py index --strategy hierarchical --reset

# Query CLI
<PYTHON> rag_foundation\buoi_07\rag.py query --strategy hierarchical --top-k 5 --question "Cơ cấu lại thời hạn trả nợ được quy định như thế nào?"
```

## 16. Chạy test

```powershell
<PYTHON> -m unittest discover -s rag_foundation\buoi_07\tests -v
```

## 17. Giải thích khái niệm

- **Strategy**: chiến lược chunking từ Buổi 05 — `hierarchical` (theo Điều/Khoản),
  `semantic` (theo đoạn văn), `fixed-size` (cắt theo số ký tự cố định).
- **Embedding model / dimension**: model và số chiều Gemini dùng để biến text
  thành vector; phải khớp giữa lúc index và lúc truy vấn, nếu không sẽ bị chặn.
- **Collection identity**: mỗi collection Chroma gắn với đúng 1 tổ hợp
  (strategy, model, dimension) — đổi 1 trong 3 sẽ ra collection khác.
- **Top-k**: số lượng đoạn (chunk) liên quan nhất được truy xuất cho mỗi câu hỏi.
- **Cosine distance**: khoảng cách góc giữa 2 vector (0 = giống hệt hướng,
  càng lớn càng khác hướng) — **không phải xác suất**, chỉ là thước đo tương đồng.
- **RAG_MAX_DISTANCE**: ngưỡng distance để 1 evidence được coi là "đủ liên quan".
- **Confidence gate**: cơ chế chặn — evidence vượt ngưỡng thì không được đưa
  vào phần sinh câu trả lời.
- **Retrieval-only**: trạng thái khi truy xuất được nguồn nhưng bước sinh câu
  trả lời (Gemini) bị lỗi hoặc trả về rỗng — vẫn hiển thị nguồn, không bịa câu trả lời.
- **Citation**: trích dẫn `[Nguồn: ..., tr. .., chunk: ...]` được ánh xạ bằng
  code từ metadata thật trong Chroma, không phải do LLM tự viết ra.

## 18. Dừng Streamlit

Chạy: `rag_foundation\buoi_05\.venv\Scripts\python.exe -m streamlit run rag_foundation\buoi_07\app.py`

Dừng bằng `Ctrl+C` trong cửa sổ terminal đang chạy.

## 19. Troubleshooting

| Vấn đề | Cách xử lý |
|---|---|
| Thiếu package | Chạy lại lệnh cài `pip install -r requirements.txt` bằng đúng interpreter Buổi 05. |
| Sai interpreter | Luôn dùng `rag_foundation/buoi_05/.venv/Scripts/python.exe` (Windows), không dùng `python`/`pip` hệ thống. |
| Thiếu API key | `validate`/`status` vẫn chạy được; `index`/`query` sẽ báo lỗi rõ, điền `GEMINI_API_KEY` vào `.env`. |
| Collection rỗng | Chạy `index --strategy <tên>` trước khi `query`. |
| Model/dimension mismatch | `status` sẽ báo cảnh báo mismatch; chạy `index --reset` để tạo lại đúng collection. |
| JSON lỗi | Xem thông báo lỗi từ `validate` — có nêu rõ tên file và vị trí record lỗi. |
| Embedding lỗi / rate limit | Gemini free tier có hạn mức request/ngày — nếu gặp lỗi 429/RESOURCE_EXHAUSTED, đợi hạn mức hồi hoặc dùng API key khác; không thử lại dồn dập. |

## 20. Giới hạn của demo

- Threshold `RAG_MAX_DISTANCE` là giá trị demo, chưa được hiệu chỉnh trên tập
  dữ liệu lớn hoặc benchmark thật.
- Retrieval semantic có thể bỏ sót thông tin liên quan nếu cách diễn đạt câu
  hỏi khác nhiều so với văn bản gốc.
- Chỉ index 1 strategy tại 1 thời điểm cho 1 collection; muốn dùng nhiều
  strategy phải tạo nhiều collection (tự động, theo tên).
- Không có OCR/reranker/hybrid search/RBAC — nằm ngoài phạm vi Buổi 07.

## 21. Cảnh báo

- **Không phải tư vấn pháp lý.** Đây là demo học tập kỹ thuật RAG.
- Threshold cần hiệu chỉnh thêm trước khi dùng cho mục đích nghiêm túc hơn.
- Retrieval có thể bỏ sót thông tin quan trọng.
- Nội dung chunk được gửi tới Gemini khi tạo embedding và khi sinh câu trả
  lời — chỉ dùng dữ liệu mà bạn được phép gửi tới dịch vụ bên ngoài.

---

## Kế hoạch kiểm thử thủ công (Manual Test Plan)

Sau khi đã `index --strategy hierarchical` với dữ liệu thật và có API key,
thử 3 câu hỏi sau bằng lệnh `query` hoặc trên Streamlit:

**A — Có khả năng thuộc tài liệu:**
`Cơ cấu lại thời hạn trả nợ được quy định như thế nào?`

**B — Có khả năng thuộc tài liệu:**
`Việc phân loại nợ và trích lập dự phòng được thực hiện như thế nào?`

**C — Ngoài phạm vi:**
`Ngân hàng nào có lãi suất tiết kiệm cao nhất hôm nay?`

Không khẳng định trước A hoặc B chắc chắn có answer — kết quả phụ thuộc vào
dữ liệu thật đã index. Kỳ vọng cho câu C: evidence không đạt threshold thì
không gọi generation, trả lời "Không tìm thấy đủ thông tin liên quan trong
tài liệu đã cung cấp.", không bịa tên ngân hàng hay lãi suất. Đây **không**
phải kết quả được bảo đảm trước khi hiệu chỉnh threshold — nếu câu C vẫn đạt
threshold, đó là false positive của retrieval/gate cần ghi nhận lại, không
được sửa thủ công để che lỗi.
