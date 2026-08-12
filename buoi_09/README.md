# Buổi 09 — Multi-query Retrieval + Parent-Child Retrieval

## 1. Mục tiêu và khác biệt so với Buổi 08

Buổi 08 chỉ retrieval trên **1 câu hỏi** và trả evidence ở cấp **chunk lẻ**.
Buổi 09 thêm 2 kỹ thuật độc lập, có thể bật riêng qua 4 mode:

| Buổi 08 | Buổi 09 |
|---|---|
| 1 câu hỏi duy nhất | Q0 + Qn biến thể do Gemini sinh (multi-query) |
| RRF 1 lần (BM25+semantic) | Thêm RRF lần 2 xuyên suốt các query (cross-query) |
| Evidence = chunk lẻ | Evidence có thể là **parent** (gộp nhiều chunk theo Điều/Chương) |
| Rerank trực tiếp chunk | Rerank parent (văn bản gộp) — vẫn dùng câu hỏi gốc |
| 4 mode (bm25/semantic/hybrid/hybrid_rerank) | 4 mode khác: single_flat/multi_flat/single_parent/multi_parent |

`rag.py`/`advanced_rag.py` của Buổi 09 là **bản sao nguyên vẹn** từ Buổi 08 —
không sửa logic. Xem `SPEC_buoi_09.md` mục 1 về lý do đặt tại
`rag_foundation/buoi_09/` (không phải `rag_advanced/buoi_09/` như tài liệu
gốc giả định).

## 2. Cấu trúc project

```
rag_foundation/buoi_09/
├── SPEC_buoi_09.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── rag.py                  (bản sao baseline từ Buổi 08)
├── advanced_rag.py          (bản sao Hybrid+Rerank từ Buổi 08)
├── hierarchical_rag.py       (MODULE MỚI — hierarchy, multi-query, cross-query RRF, parent, 4-mode answer/compare)
├── evaluate.py                (Recall@K/MRR@K/nDCG@K — cả cấp child và parent)
├── app.py                      (Streamlit — 5 tab)
├── eval/
│   └── questions.json           (5 câu hỏi mẫu, gold label needs_human_review=true)
├── tests/ (113 test, offline — xem SPEC_buoi_09.md mục 8)
├── reports/                     (report JSON do evaluate.py tạo, gitignored)
└── storage/
    ├── chroma/                   (từ Buổi 08 prepare-semantic, gitignored)
    ├── hierarchy/                 (children.json/parents.json/manifest.json, gitignored)
    └── huggingface/                (cache reranker, gitignored)
```

## 3. Điều kiện đầu vào

- Đã hoàn thành Buổi 05 (chunks) và Buổi 08 (`.venv` dùng chung, không tạo
  venv mới).
- Terminal đứng ở thư mục gốc `RAG` khi chạy lệnh tương đối bên dưới.

## 4. Cài đặt

```powershell
Copy-Item rag_foundation\buoi_09\.env.example rag_foundation\buoi_09\.env
# Mở .env, điền GEMINI_API_KEY thật
rag_foundation\buoi_05\.venv\Scripts\python.exe -m pip install -r rag_foundation\buoi_09\requirements.txt
```

Buổi 09 dùng lại đúng bộ thư viện của Buổi 08 (không thêm package mới) —
nếu đã cài cho Buổi 08 trên cùng `.venv` thì bước này gần như tức thời.

## 5. Chuẩn bị dữ liệu — 2 bước ĐỘC LẬP, cần cả hai trước khi hỏi đáp

```powershell
# Bước 1: semantic index (giống Buổi 08, Chroma riêng của Buổi 09)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\advanced_rag.py prepare-semantic --strategy hierarchical

# Bước 2: build hierarchy (children.json/parents.json) — CẦN cho mode *_parent
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py build-hierarchy
```

Mode `single_flat`/`multi_flat` chỉ cần Bước 1. Mode `single_parent`/
`multi_parent` cần cả hai.

## 6. Các lệnh CLI

```powershell
# Kiểm tra chunk hierarchical + phân bố resolution_method (read-only)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py hierarchy-audit

# Trạng thái hierarchy store (read-only, không build)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py hierarchy-status

# Xem Gemini sinh những query biến thể nào cho 1 câu hỏi
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py expand-query --question "Điều 7 quy định gì?"

# Ma trận Query x Child (per-query hybrid search + cross-query RRF)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py multi-child --question "Điều 7 quy định gì?"

# Parent candidates sau khi map+aggregate+rerank (không sinh câu trả lời)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py parent-retrieve --mode multi_parent --question "Điều 7 quy định gì?"

# So sánh 4 mode cùng lúc (KHÔNG sinh câu trả lời)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py compare --question "Điều 7 quy định gì?"

# Hỏi đáp đầy đủ (mặc định mode=multi_parent)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\hierarchical_rag.py query --mode multi_parent --question "Điều 7 quy định gì?"
```

`--mode` nhận 1 trong `single_flat | multi_flat | single_parent | multi_parent`.

## 7. Test / Evaluation / Streamlit

```powershell
# Test tự động (113 test case, hoàn toàn offline)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m unittest discover -s .\rag_foundation\buoi_09\tests -v

# Evaluation (Recall@K/MRR@K/nDCG@K cấp child VÀ parent, không generation)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_09\evaluate.py --k 5

# Streamlit dashboard (5 tab: Hỏi đáp | Query Fan-out | Parent-Child Explorer | So sánh Mode | Đánh giá)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m streamlit run .\rag_foundation\buoi_09\app.py
```

## 8. Giải thích 4 mode

- **single_flat**: chỉ Q0, evidence là chunk lẻ (giống hybrid_rerank Buổi 08).
- **multi_flat**: Q0 + biến thể, evidence vẫn là chunk lẻ nhưng ranking đã
  qua cross-query RRF.
- **single_parent**: chỉ Q0, evidence gộp theo Điều/Chương (parent).
- **multi_parent** (mặc định): Q0 + biến thể, evidence gộp theo parent —
  đầy đủ nhất, cũng tốn nhiều lệnh gọi API nhất.

Dùng tab "So sánh Mode" hoặc lệnh `compare` để thấy trực tiếp 4 mode khác
nhau ra sao trên cùng 1 câu hỏi.

## 9. Evaluation — cách suy ra parent relevance

`eval/questions.json` chỉ cần khai `relevant_chunk_ids` (cấp child, giống
Buổi 08). Với mode `single_parent`/`multi_parent`, `evaluate.py` **tự suy
ra** parent nào relevant: 1 parent được coi là relevant nếu chứa ít nhất 1
child relevant theo gold label — không cần hand-label `parent_id` (vì
`parent_id` là hash phụ thuộc `PARENT_MAX_CHARS`, không ổn định giữa các lần
build lại hierarchy).

Gold label trong `eval/questions.json` (5 câu hỏi mẫu) đều đánh dấu
`needs_human_review=true` — chưa được chuyên gia pháp lý duyệt. Không dùng
report hiện tại để khẳng định mode nào "tốt nhất" chính thức.

## 10. Troubleshooting

| Vấn đề | Cách xử lý |
|---|---|
| `hierarchy_not_ready` khi query mode `*_parent` | Chạy `hierarchical_rag.py build-hierarchy` trước. |
| `hierarchy-status` báo `stale` | Chunk nguồn đã đổi từ lần build trước — chạy lại `build-hierarchy`. |
| `query_generation_unavailable` | Gemini generation lỗi/quota hết khi sinh query biến thể — thử lại hoặc dùng mode `single_*` (không cần multi-query). |
| Semantic collection rỗng | Chạy `prepare-semantic --strategy hierarchical` (Bước 1, mục 5). |
| Reranker tải lần đầu chậm | Bình thường trên CPU — dùng lại cache trong `storage/huggingface/` (dùng chung với Buổi 08 nếu cùng thư mục Hugging Face cache). |
| API/model lỗi khi generation | Trả `retrieval_only` — vẫn hiển thị evidence, không bịa câu trả lời. |
| Thiếu API key | `hierarchy-audit`/`hierarchy-status`/BM25 phần trong `multi-child` vẫn chạy được phần lexical; các bước cần Gemini (expand-query, semantic, generation) đều báo lỗi rõ khi thiếu key. |

## 11. Không phải tư vấn pháp lý

Đây là demo học tập kỹ thuật Multi-query + Parent-Child Retrieval. Threshold
(`RERANK_MIN_SCORE`, `PARENT_MAX_CHARS`, `TOTAL_CONTEXT_MAX_CHARS`...) là giá
trị demo chưa hiệu chỉnh trên benchmark lớn. Không dùng kết quả hệ thống này
để ra quyết định pháp lý/nghiệp vụ thật mà không có kiểm tra của người có
chuyên môn.

---

## Kịch bản so sánh trực tiếp với Buổi 08 — gợi ý các câu hỏi minh hoạ

Sau khi đã `prepare-semantic` + `build-hierarchy` với dữ liệu thật và có API
key, thử bằng lệnh `compare` hoặc trên Streamlit (tab "So sánh Mode"):

**A — Câu hỏi rõ ràng, 1 Điều cụ thể:**
`Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?`
Quan sát: multi-query có sinh thêm variant hữu ích không, hay chỉ trùng lặp
Q0? single_parent/multi_parent có gộp đúng các chunk cùng Điều 7 không?

**B — Câu hỏi mơ hồ, hưởng lợi từ paraphrase:**
`Khách hàng gặp khó khăn trả nợ thì được xử lý ra sao?`
Quan sát: biến thể "exact_legal_terms" và "paraphrase" có bổ sung candidate
mà Q0 một mình bỏ sót không (xem tab Query Fan-out).

**C — Câu hỏi cần nhiều Điều/Khoản (test parent aggregation):**
`So sánh cách xử lý giữa cơ cấu lại nợ và phân loại nợ?`

**D — Out-of-scope:**
`Ngân hàng nào có lãi suất tiết kiệm cao nhất hôm nay?`
Quan sát: có mode nào bị false positive (`answered` dù không có evidence
thật) không — ghi nhận trung thực, không sửa thủ công để che lỗi (đúng
nguyên tắc đã áp dụng từ Buổi 07).

Không khẳng định trước mode nào "thắng" — dùng ranking/metric quan sát được
thực tế trên dữ liệu của bạn.
