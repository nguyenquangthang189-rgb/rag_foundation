# Buổi 08 — Advanced RAG: Hybrid Search và Reranking

## 1. Mục tiêu và khác biệt so với Buổi 07

Buổi 07 chỉ dùng **semantic retrieval** (cosine distance trên embedding
Gemini). Buổi 08 nâng cấp riêng tầng retrieval:

| Buổi 07 | Buổi 08 |
|---|---|
| Chỉ semantic retrieval | BM25 (lexical) + semantic retrieval |
| Xếp hạng theo cosine distance | Hợp nhất thứ hạng bằng Reciprocal Rank Fusion (RRF) |
| Không có tầng reranker | Cross-encoder (BAAI/bge-reranker-v2-m3) chấm lại từng cặp query–document |
| 1 danh sách evidence | Evidence có đủ rank/score từng tầng: BM25, semantic, RRF, rerank |
| Chỉ xem kết quả cuối | So sánh 4 retrieval mode (`bm25`/`semantic`/`hybrid`/`hybrid_rerank`) trên cùng câu hỏi |
| Threshold theo semantic distance | `hybrid_rerank` gate theo `RERANK_MIN_SCORE` (rerank score đã sigmoid) |
| Test logic RAG | Thêm Recall@K, MRR@K, nDCG@K và rank movement |

`rag.py` của Buổi 08 là **bản sao nguyên vẹn** `buoi_07/rag.py` (baseline
semantic), tự dùng `.env`/`storage/chroma/` riêng — không sửa/động vào
Buổi 05–07.

## 2. Sơ đồ pipeline

```
                         ┌→ BM25 lexical candidates ───────┐
Question → tokenize ─────┤                                  ├→ RRF fusion
                         └→ Gemini semantic candidates ────┘
                                                               ↓
                                                     Cross-encoder reranker
                                                               ↓
                                              Final evidence → Gemini answer
```

## 3. Cấu trúc project

```
rag_foundation/buoi_08/
├── SPEC_buoi_08.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── rag.py               (bản sao baseline semantic từ Buổi 07)
├── advanced_rag.py       (BM25 + RRF + reranker + advanced answer + compare)
├── evaluate.py            (Recall@K, MRR@K, nDCG@K)
├── app.py                 (Streamlit — 4 tab)
├── eval/
│   └── questions.json      (8 câu hỏi mẫu, gold label needs_human_review=true)
├── tests/
│   ├── __init__.py
│   ├── _common.py            (helper test, không phải test tự chạy)
│   ├── test_bm25.py
│   ├── test_semantic.py
│   ├── test_rrf.py
│   ├── test_reranker.py
│   ├── test_hybrid.py
│   ├── test_answer.py
│   ├── test_evaluate.py
│   ├── test_config_isolation.py
│   └── fixtures/
│       └── chunks_advanced_sample.json  (8 chunk pháp lý mô phỏng)
├── reports/                 (report JSON do evaluate.py tạo, gitignored)
└── storage/
    ├── chroma/               (tạo khi prepare-semantic, gitignored)
    └── huggingface/          (cache reranker, tạo khi rerank thật, gitignored)
```

## 4. Điều kiện đầu vào

- Đã hoàn thành Buổi 05 (`rag_foundation/buoi_05/output/chunks/*.json`,
  `.venv/` hoạt động) và Buổi 07 (baseline `rag.py` được sao chép từ đây).
- Terminal đứng tại thư mục gốc `RAG` (chứa trực tiếp `rag_foundation/`)
  khi chạy lệnh tương đối bên dưới, hoặc dùng đường dẫn tuyệt đối tương ứng.

## 5. Dùng `.venv` của Buổi 05 — KHÔNG tạo venv mới

- Windows: `rag_foundation/buoi_05/.venv/Scripts/python.exe`
- Linux/macOS: `rag_foundation/buoi_05/.venv/bin/python`

## 6. Cài requirements

```powershell
rag_foundation\buoi_05\.venv\Scripts\python.exe -m pip install -r rag_foundation\buoi_08\requirements.txt
```

**Cảnh báo tài nguyên:** `torch` + `transformers` khá nặng (tải có thể mất
vài phút và vài trăm MB–1GB tuỳ hệ điều hành). Lần đầu chạy mode
`hybrid_rerank` (hoặc CLI `rerank`), chương trình sẽ tự tải model
`BAAI/bge-reranker-v2-m3` từ Hugging Face vào `storage/huggingface/` — cần
Internet, dung lượng đĩa (~1-2GB) và RAM; chạy trên CPU sẽ chậm hơn GPU.
Việc này CHỈ xảy ra khi bạn chủ động chạy `rerank`/`hybrid_rerank`/`compare`
— không tự tải khi import, `status`, hay chạy test.

## 7. Tạo `.env` từ `.env.example`

```powershell
Copy-Item rag_foundation\buoi_08\.env.example rag_foundation\buoi_08\.env
```

Mở `.env`, điền `GEMINI_API_KEY` thật (lấy tại aistudio.google.com — có thể
dùng lại key của Buổi 07, hoặc tạo key mới nếu key cũ đã hết quota free-tier
trong ngày).

## 8. Chuẩn bị semantic index (Buổi 08 có Chroma riêng, KHÔNG dùng chung Buổi 07)

```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py prepare-semantic --strategy hierarchical
```

## 9. Các lệnh CLI

```powershell
# Status (read-only — không tạo collection, không gọi Gemini, không tải reranker)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py status --strategy hierarchical

# BM25 (chỉ lexical, không cần API key/index)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py bm25 --strategy hierarchical --question "Điều 7 quy định gì?"

# Hybrid (BM25 + semantic + RRF)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py hybrid --strategy hierarchical --question "Điều 7 quy định gì?"

# Rerank (tải model lần đầu nếu chưa có cache — có thể chậm)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py rerank --strategy hierarchical --question "Điều 7 quy định gì?"

# So sánh 4 mode cùng lúc (KHÔNG sinh câu trả lời)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py compare --strategy hierarchical --question "Điều 7 quy định gì?"

# Hỏi đáp đầy đủ (mặc định mode=hybrid_rerank)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\advanced_rag.py query --mode hybrid_rerank --strategy hierarchical --question "Điều 7 quy định gì?"
```

## 10. Test / Evaluation / Streamlit

```powershell
# Test tự động (86 test case, hoàn toàn offline — không tải model/gọi API)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m unittest discover -s .\rag_foundation\buoi_08\tests -v

# Evaluation (Recall@K/MRR@K/nDCG@K trên eval/questions.json, không generation)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_08\evaluate.py --strategy hierarchical --k 5

# Streamlit dashboard
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m streamlit run .\rag_foundation\buoi_08\app.py
```

## 11. Giải thích các loại điểm số

- **BM25 score**: điểm lexical (khớp từ khoá) — **cao hơn tốt hơn**, không
  phải xác suất.
- **Cosine distance** (semantic): khoảng cách góc vector — **thấp hơn tốt
  hơn**, không phải xác suất.
- **RRF score**: hợp nhất theo *thứ hạng* (không cộng trực tiếp 2 loại
  score khác thang đo) — **cao hơn tốt hơn**.
- **Rerank score**: sigmoid(logit) của cross-encoder, trong khoảng [0,1] —
  **cao hơn tốt hơn**, nhưng **KHÔNG phải xác suất đúng của câu trả lời**,
  chỉ là điểm liên quan đã chuẩn hoá của model.

## 12. Candidate K và Final K

- `BM25_CANDIDATES` / `SEMANTIC_CANDIDATES`: số ứng viên lấy ra ở mỗi nhánh
  trước khi hợp nhất.
- `RERANK_CANDIDATES`: số ứng viên đầu (theo `fused_rank`) được đưa vào
  reranker chấm điểm — không rerank toàn bộ union để tiết kiệm chi phí.
- `FINAL_TOP_K`: số evidence cuối cùng hiển thị/đưa vào generation, dùng
  chung cho cả 4 mode để so sánh công bằng. Yêu cầu `FINAL_TOP_K <= RERANK_CANDIDATES`.

## 13. Evaluation metrics và giới hạn gold labels

`evaluate.py` tính Recall@K, MRR@K, nDCG@K (binary relevance) trên
`eval/questions.json` — file này chỉ có **8 câu hỏi mẫu tự soạn**, mọi gold
label đều đánh dấu `needs_human_review=true` vì **chưa được chuyên gia pháp
lý duyệt**. Không dùng report hiện tại để khẳng định mode nào "tốt nhất"
một cách chính thức — chỉ dùng để minh hoạ cách đo và so sánh tương đối.

## 14. Troubleshooting

| Vấn đề | Cách xử lý |
|---|---|
| Thiếu package | Cài lại bằng đúng interpreter Buổi 05 (`pip install -r requirements.txt`). |
| `torch`/`transformers` cài lỗi/lâu | Kiểm tra kết nối mạng và dung lượng đĩa trống; có thể cài riêng `pip install torch transformers` rồi cài phần còn lại. |
| Reranker tải lần đầu rất chậm | Bình thường trên CPU — model ~500MB-1GB, lần sau dùng cache trong `storage/huggingface/` nên nhanh hơn. |
| Model download lỗi | Status trả `reranker_unavailable`, không dùng RRF giả làm rerank; kiểm tra mạng rồi thử lại. |
| Thiếu RAM khi chạy reranker | Giảm `RERANK_BATCH_SIZE`, `RERANK_CANDIDATES`; nếu vẫn không đủ, dùng mode `hybrid` (không rerank) để demo. |
| Thiếu API key | `status`/`bm25` vẫn chạy; `prepare-semantic`/mode có semantic đều báo lỗi rõ khi thiếu key. |
| Semantic collection rỗng | Chạy `prepare-semantic --strategy <tên>` trước khi dùng mode `semantic`/`hybrid`/`hybrid_rerank`. |
| API/model lỗi khi generation | Trả `retrieval_only` — vẫn hiển thị evidence, không bịa câu trả lời. |

## 15. Không phải tư vấn pháp lý

Đây là demo học tập kỹ thuật Advanced RAG (Hybrid Search + Reranking).
Threshold (`RAG_MAX_DISTANCE`, `RERANK_MIN_SCORE`) là giá trị demo chưa hiệu
chỉnh trên benchmark lớn. Không dùng kết quả của hệ thống này để đưa ra
quyết định pháp lý hay nghiệp vụ thật mà không có sự kiểm tra của người có
chuyên môn.

---

## Kịch bản so sánh trực tiếp với Buổi 07 — 4 câu hỏi minh hoạ

Sau khi đã `prepare-semantic --strategy hierarchical` với dữ liệu thật và có
API key, thử bằng lệnh `compare` / `query` hoặc trên Streamlit (tab "So
sánh Retrieval"):

**A — Exact legal reference:**
`Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?`
Quan sát: BM25 có bắt đúng "Điều 7" không? RRF có đưa chunk xuất hiện ở cả
2 nhánh lên cao không? Reranker có thay đổi thứ hạng không?

**B — Paraphrase semantic:**
`Khách hàng gặp khó khăn có thể được điều chỉnh kỳ hạn trả nợ ra sao?`
Quan sát: semantic có bổ sung được candidate mà lexical (BM25) bỏ sót không.

**C — Multi-concept:**
`Phân loại nợ và trích lập dự phòng được thực hiện như thế nào?`

**D — Out-of-scope:**
`Ngân hàng nào có lãi suất tiết kiệm cao nhất hôm nay?`
Quan sát: gate của mode `hybrid_rerank` có chặn generation không. Nếu vẫn
`answered`, đó là false positive của retrieval/gate cần ghi nhận lại —
**không sửa thủ công để che lỗi** (đúng nguyên tắc đã áp dụng ở Buổi 07).

Không khẳng định trước mode nào "thắng" — dùng ranking/metric thực tế quan
sát được trên dữ liệu thật của bạn.
