# Buổi 05 — Lab 1 (Phần 1): OCR & Chunking

Bước đầu tiên của Lab 1: chuyển văn bản Thông tư từ PDF sang text bằng OCR,
rồi cắt thành chunk theo 3 chiến lược khác nhau để so sánh.

## Kết quả 3 chiến lược chunking

| Chiến lược | Cách cắt | Số chunk | Độ dài TB |
|---|---|---|---|
| Fixed-size | 500 ký tự/chunk | 507 | ~500 ký tự |
| Semantic | tách theo đoạn văn (`\n\n`) | 677 | ~372 ký tự |
| Hierarchical | tách theo "Điều X" | 31 | ~8.172 ký tự |

**Nhận xét:** Hierarchical giữ trọn ngữ nghĩa của một Điều luật, dù điểm
similarity không phải cao nhất — đúng bài học của buổi giảng. Khi thử câu hỏi
không liên quan, khoảng cách tăng rõ rệt ở cả 3 chiến lược, đây là cơ sở để
đặt ngưỡng từ chối trả lời ở các buổi sau.

## Cấu trúc

```
buoi_05/
├── src/                         mã nguồn gốc (chạy tại project agribank-lab1)
│   ├── ocr_thongtu.py            OCR PDF → Markdown bằng LlamaParse (result_type="markdown", language="vi")
│   ├── chunking.py               3 hàm chunking, xuất ra data/chunks_*.json
│   ├── embedding.py              embed từng chiến lược → 3 collection riêng trong ChromaDB
│   └── streamlit_app.py          giao diện 3 cột so sánh kết quả truy vấn song song
├── convert_chunks.py            chuẩn hoá chunks sang schema Buổi 06 yêu cầu
└── output/chunks/               đầu ra chuẩn — Buổi 06 đọc từ đây
    ├── chunks_hierarchical.json      31 chunk (đang dùng)
    └── tam_thoi/
        ├── chunks_fixed_size.json    507 chunk
        └── chunks_semantic.json      677 chunk
```

## Luồng chạy

```
data/thong_tu_mau.pdf
   └─ ocr_thongtu.py    → data/thong_tu_markdown.md   (253.352 ký tự)
        └─ chunking.py  → data/chunks_{fixed_size,semantic,hierarchical}.json
             ├─ embedding.py     → ChromaDB (3 collection) → streamlit_app.py so sánh
             └─ convert_chunks.py → output/chunks/*.json  (schema chuẩn cho Buổi 06)
```

## Cách chạy

```powershell
pip install llama-parse chromadb streamlit python-dotenv sentence-transformers
copy .env.example .env          # điền LLAMA_CLOUD_API_KEY lấy tại llamacloud.ai

python src/ocr_thongtu.py       # cần file data/thong_tu_mau.pdf
python src/chunking.py
python src/embedding.py         # lần đầu sẽ tải model MiniLM, mất vài phút
streamlit run src/streamlit_app.py
```

Model embedding: `paraphrase-multilingual-MiniLM-L12-v2` (SentenceTransformer).

## Ghi chú

- `src/` là bản sao mã nguồn từ project gốc `agribank-lab1/`. Các script dùng
  đường dẫn tương đối `data/...` nên cần chạy tại thư mục có sẵn `data/`.
- File PDF gốc và `thong_tu_markdown.md` không đưa lên repo — nội dung đã nằm
  trong các file chunk JSON ở `output/chunks/`.
- `convert_chunks.py` bổ sung các trường `chunk_id`, `strategy`, `source`,
  `page_start`, `page_end`, `text` vì đầu ra gốc chỉ là mảng string thô.
  `page_start`/`page_end` để `null` do bước OCR không lưu ranh giới trang.
