import json
import chromadb
from sentence_transformers import SentenceTransformer

print("Dang tai model embedding (lan dau co the mat vai phut de tai model)...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

client = chromadb.PersistentClient(path="chroma_db")

strategies = ["fixed_size", "semantic", "hierarchical"]

for strategy in strategies:
    with open(f"data/chunks_{strategy}.json", encoding="utf-8") as f:
        chunks = json.load(f)

    # Moi chien luoc luu vao 1 collection rieng de de so sanh
    collection = client.get_or_create_collection(name=f"thongtu_{strategy}")

    print(f"Dang tao embedding cho chien luoc '{strategy}' ({len(chunks)} chunks)...")
    embeddings = model.encode(chunks).tolist()

    ids = [f"{strategy}_{i}" for i in range(len(chunks))]
    metadatas = [
        {"strategy": strategy, "chunk_index": i, "source": "thong_tu_mau.pdf"}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )
    print(f"Da luu {len(chunks)} chunks vao ChromaDB collection 'thongtu_{strategy}'")

print("Hoan tat! Du lieu da san sang de truy van.")