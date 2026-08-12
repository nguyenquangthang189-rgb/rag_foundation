import json
import os

SRC_DIR = r"C:\Users\Dell\agribank-lab1\data"
DST_DIR = r"C:\Users\Dell\RAG\rag_foundation\buoi_05\output\chunks"
SOURCE_PDF = "thong_tu_mau.pdf"

os.makedirs(DST_DIR, exist_ok=True)

strategies = {
    "fixed_size": "chunks_fixed_size.json",
    "semantic": "chunks_semantic.json",
    "hierarchical": "chunks_hierarchical.json",
}

for strategy, filename in strategies.items():
    with open(os.path.join(SRC_DIR, filename), encoding="utf-8") as f:
        raw_chunks = json.load(f)

    converted = []
    for i, text in enumerate(raw_chunks, start=1):
        converted.append({
            "chunk_id": f"{strategy}_{i:04d}",
            "strategy": strategy,
            "source": SOURCE_PDF,
            "page_start": None,
            "page_end": None,
            "text": text,
        })

    out_path = os.path.join(DST_DIR, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"{strategy}: {len(converted)} chunks -> {out_path}")

print("XONG.")
