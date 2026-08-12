# SPEC Buổi 09 — Multi-query Retrieval + Parent-Child Retrieval (as-built)

## 1. Vị trí thư mục — khác biệt so với tài liệu gốc

Tài liệu gốc `Buoi_09.md` giả định Buổi 08 (baseline mà Buổi 09 kế thừa) nằm
ở `rag_advanced/buoi_08/`. Nhưng theo đúng SPEC gốc của chính Buổi 08
(`Buoi_08.md`), Buổi 08 thực tế được xây tại `rag_foundation/buoi_08/` — nối
tiếp đúng cấu trúc đã dùng xuyên suốt Buổi 05–08. Buổi 09 giữ nguyên quy ước
này và được đặt tại `rag_foundation/buoi_09/` thay vì `rag_advanced/buoi_09/`
để nhất quán với toàn bộ dự án — **không phải do làm sai theo tài liệu gốc**,
mà là bảo toàn tính nhất quán cấu trúc đã thiết lập từ Buổi 05.

`rag.py` và `advanced_rag.py` trong `buoi_09/` là **bản sao nguyên vẹn**
tương ứng từ `buoi_08/rag.py` và `buoi_08/advanced_rag.py` — không sửa logic,
chỉ cập nhật docstring. Không động vào Buổi 05–08.

## 2. Kiến trúc pipeline

```
                    ┌→ Q0 (câu hỏi gốc, không đổi)
Question ───────────┤
                    └→ Gemini sinh Q1..Qn (1 lệnh gọi generation, structured JSON)
                              │
                    Mỗi Qi → Hybrid Search (BM25+semantic+RRF nội tại, Buổi 08)
                              │
                    Cross-query RRF (RRF lần 2, xuyên suốt các query, có trọng
                    số riêng cho Q0 vs Qn)
                              │
              ┌──────────────┴──────────────┐
     mode *_flat (unit=child)      mode *_parent (unit=parent)
              │                              │
     Cross-encoder rerank            Child → Parent mapping (hierarchy store)
     (child text, câu hỏi gốc)       → Parent aggregation (RRF theo child rank)
              │                      → Context budget (TOTAL_CONTEXT_MAX_CHARS)
              │                      → Cross-encoder rerank (parent text, câu hỏi gốc)
              └──────────────┬──────────────┘
                     Evidence đạt ngưỡng RERANK_MIN_SCORE
                              │
                       Gemini sinh câu trả lời + trích dẫn [E..]/[P..]
```

4 mode: `single_flat` | `multi_flat` | `single_parent` | `multi_parent`
(mặc định). Multi-query variants **chỉ dùng để retrieval** — không bao giờ
đưa vào prompt sinh câu trả lời hay được coi là bằng chứng. Rerank cuối cùng
(child hoặc parent) **luôn dùng câu hỏi gốc Q0**, không dùng biến thể.

## 3. Hierarchy resolution — thứ tự ưu tiên

1. **metadata** (field `structure` trên chunk — độ ưu tiên cao nhất, nhưng
   **schema chunk hiện tại của Buổi 05 không có field này**, nên nhánh này
   trên thực tế chỉ kích hoạt nếu schema được mở rộng sau này; được kiểm thử
   độc lập bằng cách gọi `resolve_hierarchy()` trực tiếp với dữ liệu có
   `structure`, không qua `rag.load_chunks()`).
2. **heading_inferred** — regex nhận diện Chương/Điều/Khoản/Điểm ở **đầu**
   text (không nhận diện citation giữa câu, ví dụ "...theo khoản 2 điều 5
   nêu trên..." không bị coi là heading).
3. **carried_forward** — kế thừa Chương/Điều/Khoản gần nhất **trong cùng
   nguồn** (source), sắp xếp theo số thứ tự đuôi của `chunk_id` (numeric,
   không phải so sánh chuỗi).
4. **document_fallback** — chưa từng xác định được Điều nào trong nguồn đó.

Không bao giờ mang trạng thái carry sang nguồn (source) khác. Mỗi child có
`resolution_method`, `ambiguous` (bool), `warnings` (list).

## 4. Parent building

Gom child theo `(source, article_key)`, chia thành window tôn trọng
`PARENT_MAX_CHARS`, **không bao giờ cắt giữa 1 child**. `parent_id` ổn định:
`sha256(f"{source}|{article_key}|{window_index}")[:16]`. Text parent là
**ghép nguyên văn** các child text (không tóm tắt bằng LLM). Child đơn lẻ
vượt `PARENT_MAX_CHARS` vẫn được giữ nguyên vẹn, kèm warning
`oversized_single_child`.

## 5. Atomic hierarchy store

`storage/hierarchy/{children.json,parents.json,manifest.json}` ghi theo
pattern temp-file-rồi-`os.replace()`. `manifest.json` có fingerprint (sha256
nội dung file chunk đã sort) để phát hiện stale. `hierarchy_status()` chỉ
đọc — không mkdir/build/mutate.

## 6. Multi-query generator

**Đúng 1 lệnh gọi Gemini Generation API** sinh các biến thể (Q1..Qn) qua
`google.genai.types.GenerateContentConfig(response_mime_type="application/json",
response_json_schema={...})` — đã xác minh 2 field này tồn tại thật trong
`google-genai==2.17.0` (introspect `GenerateContentConfig.model_fields`, không
đoán). Code tự dựng Q0 từ câu hỏi gốc (NFC-normalize, trim) — **không gửi Q0
cho Gemini viết lại**. Có cache trong tiến trình theo hash(câu hỏi+config).
Validation: normalize, dedupe theo casefold, giới hạn độ dài/số lượng, và
kiểm tra bảo toàn tham chiếu pháp lý (Điều/Khoản/Điểm/năm/số hiệu văn bản)
riêng cho variant `focus="exact_legal_terms"` — nếu model không giữ đúng số
Điều/Khoản của câu hỏi gốc, variant đó bị loại (không âm thầm chấp nhận).
Lỗi sinh query → status `query_generation_unavailable`, không coi là thành
công một phần.

## 7. Ngân sách lệnh gọi Generation API

Mode `multi_parent`/`multi_flat` tối đa **2 lệnh gọi Generation API** mỗi
câu hỏi trong `answer()`: 1 cho mở rộng query + 1 cho sinh câu trả lời. Mode
`single_*` chỉ 1 (sinh câu trả lời). `compare()` **không bao giờ** sinh câu
trả lời — chỉ tốn lệnh gọi mở rộng query cho mode multi (và 2 mode multi
dùng CHUNG 1 cache nội bộ trong 1 lần gọi `compare()`, nên chỉ tốn 1 lệnh gọi
mở rộng cho cả `multi_flat` lẫn `multi_parent`, không phải 2). Lệnh gọi
embedding (semantic candidate mỗi query variant) được tính riêng, không nằm
trong ngân sách này.

## 8. Test suite (113 test, offline, không gọi Chroma/Gemini/reranker thật)

| File | Số test | Phạm vi |
|---|---|---|
| `test_hierarchy.py` | 33 | detect_heading, resolve_hierarchy (4 nhánh + ambiguous + numeric ordering + no-cross-source-carry), build_parents (window split, stable id, oversized child, 1-parent-per-child), atomic store I/O + staleness |
| `test_multiquery.py` | 19 | build_query_set (dedup, max count/chars, malformed item, generator exception, cache, legal-ref-preservation) |
| `test_cross_query_rrf.py` | 11 | cross_query_rrf (hand-calculated RRF, metadata conflict), per_query_retrieval (Q0 fail raises, variant fail continues) |
| `test_parent_pipeline.py` | 17 | map_children_to_parents, aggregate_parents (hand-calculated score, child_limit), apply_context_budget, rerank_parents |
| `test_answer_modes.py` | 16 | answer() 4 mode end-to-end, edge case (insufficient_evidence/query_generation_unavailable/hierarchy_not_ready/reranker_unavailable/generation lỗi), compare() |
| `test_evaluate.py` | 17 | metrics thuần, derive parent relevance từ child gold label, _ranked_ids_for_mode 4 mode, evaluate() end-to-end |

Dependency-injection pattern giống Buổi 08: `embed_fn`, `query_generator_fn`,
`rerank_score_fn`, `generate_fn` đều injectable — test không cần Internet,
API key thật, hay tải model thật.
