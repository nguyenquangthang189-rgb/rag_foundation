# SPEC_buoi_08.md — Advanced RAG (Hybrid Search + Reranking)

## 1. Workspace và security
- Vùng được đọc: `rag_foundation/buoi_05/output/chunks/`, `rag_foundation/buoi_05/.venv/`,
  `rag_foundation/buoi_07/` (chỉ đọc để tham khảo), `rag_foundation/buoi_08/`.
- Vùng được ghi: chỉ `rag_foundation/buoi_08/`.
- Không sửa code/dữ liệu/storage/`.env` của Buổi 05–07.
- Không in/hard-code API key, không in raw `.env`, không commit `.env`,
  Hugging Face cache hay Chroma storage.
- Không tải reranker khi import module, chạy `status` hoặc chạy test.

## 2. Quan hệ với Buổi 05 và Buổi 07
- Buổi 05 là nguồn dữ liệu chunk JSON (black box), chỉ đọc.
- `rag.py` của Buổi 08 là **bản sao nguyên vẹn** `buoi_07/rag.py` (không sửa
  logic), tự dùng `.env` và `storage/chroma/` riêng của Buổi 08 nhờ mọi path
  đều suy ra từ `Path(__file__)`. Không import runtime trực tiếp từ thư mục
  `buoi_07/`.

## 3. Data contract
Kế thừa nguyên vẹn từ Buổi 07: mỗi chunk có `chunk_id`, `strategy`, `source`,
`page_start`, `page_end`, `text`. Loader/validator dùng lại `rag.load_chunks`
— không đọc JSON lần thứ hai bằng pipeline riêng.

## 4. BM25 tokenizer/retrieval contract
- `tokenize_vi_legal(text)`: NFC normalize → `casefold()` → tách token
  Unicode `[^\W_]+` (giữ chữ tiếng Việt và số, loại dấu câu/khoảng trắng).
  Không stemming, không tự bỏ stopword. Cùng hàm dùng cho corpus và query.
- `rank_bm25.BM25Okapi`, index in-memory (không pickle, không DB riêng).
- `bm25_search(question, chunks, candidate_k)`: `candidate_k = min(candidate_k, corpus_size)`,
  score cao hơn xếp trước, tie-break theo `chunk_id`, không lọc theo score=0.

## 5. Semantic candidate contract
- Dùng lại `rag.py`: loader/config/embedding/Chroma. `embed_query_text`,
  `collection_name`, `check_collection_metadata`.
- `n_results = min(candidate_k, collection.count())`, distance thấp hơn xếp
  trước, giữ đúng thứ tự Chroma trả về, không suy ra similarity giả.
- `status()` read-only: không tạo collection, không gọi Gemini, không tải
  reranker.

## 6. RRF fusion contract
```
rrf_score = bm25_weight/(rrf_k+bm25_rank)   nếu có bm25_rank
          + semantic_weight/(rrf_k+semantic_rank)   nếu có semantic_rank
```
- Union theo `chunk_id`, không duplicate. Metadata (source/page) lệch giữa 2
  nhánh cho cùng `chunk_id` → `RetrievalError`.
- Candidate chỉ có 1 nhánh vẫn được giữ (field nhánh kia = `null`).
- Sort giảm dần theo `rrf_score`; tie-break: best rank giữa 2 nhánh → semantic
  rank → BM25 rank → `chunk_id`. `fused_rank` gán từ 1.
- Không cộng trực tiếp raw BM25 score với cosine distance.

## 7. Cross-encoder reranker contract
- Model mặc định `BAAI/bge-reranker-v2-m3` (`transformers` + `torch`),
  KHÔNG `trust_remote_code=True`.
- Lazy-load: chỉ tải khi mode `hybrid_rerank` (hoặc CLI `rerank`) thực sự
  chạy — không tải khi import/status/BM25/semantic/hybrid/test.
- Cache trong `storage/huggingface/`. In cảnh báo trước lần tải đầu.
- Rerank tối đa `min(RERANK_CANDIDATES, union_count)` candidate đầu (theo
  `fused_rank`). `rerank_raw_score` = logit gốc; `rerank_score` = sigmoid(logit)
  — **không phải xác suất đúng**. Sort theo `rerank_score` giảm dần, tie-break
  `fused_rank` rồi `chunk_id`. `rank_change = fused_rank - rerank_rank`.
  Chỉ trả `FINAL_TOP_K` sau cùng.
- Nhận `score_fn` optional injectable để test — không tải model thật trong
  test. Lỗi tải/chấm điểm → `RerankerUnavailableError`, không âm thầm dùng
  RRF thay thế.

## 8. Final evidence và citation contract
- Evidence giữ đủ: source/page/chunk_id/text, BM25 rank/score, semantic
  rank/distance, RRF score/fused rank, rerank raw/normalized score, rerank
  rank/rank change, `accepted`. Field không áp dụng = `null`.
- Gate: `semantic` dùng cosine (`RAG_MAX_DISTANCE`, kế thừa Buổi 07);
  `hybrid_rerank` dùng `rerank_score >= RERANK_MIN_SCORE`; `bm25`/`hybrid`
  là mode chẩn đoán — muốn gọi generation cần ít nhất 1 candidate cũng đạt
  gate semantic distance (tra cứu chéo bằng 1 lệnh gọi semantic candidates
  bổ sung cho mode `bm25`; mode `hybrid` dùng ngay field `semantic_distance`
  đã có trong candidate hợp nhất).
- Citation lấy từ metadata thật (dùng lại `rag._build_prompt` /
  `rag._extract_and_map_citations`); nhãn giả (`[E99]`) bị loại, sinh
  warning, không tạo citation giả.
- `status`: `answered | insufficient_evidence | retrieval_only | reranker_unavailable`.
  Generation gọi tối đa 1 lần cho 1 lần `answer()`.

## 9. Pipeline trace contract
Mỗi kết quả `answer()` có `trace`: `bm25_candidates`, `semantic_candidates`,
`overlap`, `union`, `reranked`, `accepted`, `generation_called`,
`latency_ms{bm25,semantic,fusion,rerank,generation,total}` (đo bằng
`time.perf_counter()`, chỉ để quan sát).

## 10. Evaluation metrics contract
- `evaluate.py`: Recall@K, MRR@K, nDCG@K (binary relevance), latency
  mean/p50 — cùng corpus/strategy/query/k cho mọi mode, không gọi generation.
- Gold labels (`eval/questions.json`) có thể còn `needs_human_review=true` —
  report phải cảnh báo, không tuyên bố mode "thắng" chính thức khi đó.
- Lỗi 1 câu hỏi ghi vào `failures`, không bỏ âm thầm.
- Report JSON lưu `reports/` kèm timestamp/config/model identity.

## 11. Offline testing contract
`unittest`, không Internet, không Gemini thật, không tải Hugging Face model,
fake deterministic embedding/reranker chỉ trong test, temporary Chroma
storage, không dùng `.env` thật. 86 test case bao phủ: tokenizer/BM25 (17),
semantic (8), RRF (11), reranker (12), hybrid integration (3), advanced
answer + compare (15), evaluate metrics (12), config validation + isolation
(12), = 90 methods trong 86 test runs (một số nhóm gộp).

## 12. UI comparison contract
Streamlit 4 tab: Hỏi đáp | So sánh Retrieval (4 mode, không generation) |
Pipeline Trace | Đánh giá (chỉ đọc report JSON có sẵn). Không tự index/tải
model/gọi API khi mở trang — mọi hành động cần bấm nút.
