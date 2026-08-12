import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="RAG Lab 1 - So sanh Chunking", layout="wide")

@st.cache_resource
def load_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_resource
def load_client():
    return chromadb.PersistentClient(path="chroma_db")

model = load_model()
client = load_client()

st.title("Lab 1: So sanh chien luoc Chunking cho RAG")
st.caption("Du lieu: Thong tu mau NHNN - da xu ly qua LlamaParse OCR")

query = st.text_input("Nhap cau hoi:", placeholder="Vi du: Dieu kien de duoc vay von la gi?")
top_k = st.slider("So luong ket qua (top-k):", 1, 5, 3)

if st.button("Tim kiem") and query:
    query_embedding = model.encode([query]).tolist()

    strategies = ["fixed_size", "semantic", "hierarchical"]
    cols = st.columns(3)

    for col, strategy in zip(cols, strategies):
        with col:
            st.subheader(strategy)
            collection = client.get_collection(name=f"thongtu_{strategy}")
            results = collection.query(query_embeddings=query_embedding, n_results=top_k)

            docs = results["documents"][0]
            distances = results["distances"][0]

            for i, (doc, dist) in enumerate(zip(docs, distances)):
                st.markdown(f"**Ket qua {i+1}** (khoang cach: {dist:.3f})")
                st.text(doc[:400] + ("..." if len(doc) > 400 else ""))
                st.divider()

st.sidebar.header("Thong tin")
st.sidebar.write("So sanh 3 chien luoc: Fixed-size, Semantic, Hierarchical")
st.sidebar.write("Khoang cach cang nho = cang lien quan")