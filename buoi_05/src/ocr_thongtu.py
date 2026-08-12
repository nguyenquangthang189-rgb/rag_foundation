import os
from dotenv import load_dotenv
from llama_parse import LlamaParse

load_dotenv()

parser = LlamaParse(
    api_key=os.getenv("LLAMA_CLOUD_API_KEY"),
    result_type="markdown",  # xuất ra định dạng Markdown, giữ cấu trúc bảng biểu
    language="vi",           # chỉ định ngôn ngữ tiếng Việt
)

print("Dang gui file len LlamaParse de OCR, vui long doi...")
documents = parser.load_data("data/thong_tu_mau.pdf")

full_text = "\n\n".join([doc.text for doc in documents])

with open("data/thong_tu_markdown.md", "w", encoding="utf-8") as f:
    f.write(full_text)

print(f"Hoan tat! Da luu {len(full_text)} ky tu vao data/thong_tu_markdown.md")