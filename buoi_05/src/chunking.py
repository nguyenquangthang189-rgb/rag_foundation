import re
import json

with open("data/thong_tu_markdown.md", encoding="utf-8") as f:
    text = f.read()

def fixed_size_chunking(text, chunk_size=500):
    """Chia theo so luong ky tu co dinh"""
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def semantic_chunking(text):
    """Chia theo doan van (dua vao dau xuong dong kep)"""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]

def hierarchical_chunking(text):
    """Chia theo cau truc phap ly: moi 'Dieu X' la mot chunk rieng"""
    parts = re.split(r'(?=Điều\s+\d+)', text)
    return [p.strip() for p in parts if p.strip()]

strategies = {
    "fixed_size": fixed_size_chunking(text),
    "semantic": semantic_chunking(text),
    "hierarchical": hierarchical_chunking(text),
}

for name, chunks in strategies.items():
    with open(f"data/chunks_{name}.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    lengths = [len(c) for c in chunks]
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    print(f"{name}: {len(chunks)} chunks, do dai trung binh {avg_len:.0f} ky tu")