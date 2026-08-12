import os
import glob
import json
import socket
import sqlite3
import traceback
from dotenv import load_dotenv
import google.genai as genai
from google.genai import types

# Load environment variables
load_dotenv()

# Import google-genai at module level to resolve namespace package google properly
import google.genai as genai
from google.genai import types


def get_db_connection():
    """Establish and return database connection and its type ('postgres' or 'sqlite')."""
    pg_host = os.environ.get("POSTGRES_HOST", "localhost")
    pg_port = os.environ.get("POSTGRES_PORT", "5432")
    pg_db = os.environ.get("POSTGRES_DB", "rag_db")
    pg_user = os.environ.get("POSTGRES_USER", "postgres")
    pg_password = os.environ.get("POSTGRES_PASSWORD", "")
    
    try:
        import psycopg
        # Connect to postgres default DB with short timeout to check if running
        conn = psycopg.connect(
            host=pg_host,
            port=pg_port,
            dbname=pg_db,
            user=pg_user,
            password=pg_password,
            connect_timeout=2
        )
        return conn, "postgres"
    except Exception:
        # Fallback to local SQLite file named '.db'
        db_path = os.path.join(os.path.dirname(__file__), ".db")
        conn = sqlite3.connect(db_path)
        return conn, "sqlite"

def init_db(conn, db_type):
    """Initialize chunks table in the database."""
    if db_type == "postgres":
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id VARCHAR(100) PRIMARY KEY,
                    strategy VARCHAR(50),
                    source VARCHAR(255),
                    page_start INT,
                    page_end INT,
                    text TEXT
                )
            """)
            conn.commit()
    else:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                strategy TEXT,
                source TEXT,
                page_start INTEGER,
                page_end INTEGER,
                text TEXT
            )
        """)
        conn.commit()

def get_chroma_client():
    """Detect if Chroma Server is running, otherwise use Embedded Local Client."""
    import chromadb
    
    # Check if Chroma Server is listening on localhost:8000
    server_running = False
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        s.connect(("localhost", 8000))
        s.close()
        server_running = True
    except Exception:
        pass
        
    if server_running:
        return chromadb.HttpClient(host="localhost", port=8000), "server"
    else:
        # Use Embedded Local Client and persist data to storage/chroma/
        storage_path = os.path.join(os.path.dirname(__file__), "storage", "chroma")
        os.makedirs(storage_path, exist_ok=True)
        return chromadb.PersistentClient(path=storage_path), "embedded"

def index():
    """
    Read all JSON files from buoi_05 output chunks,
    generate embeddings with Gemini (dim=384),
    save chunk metadata/text to PostgreSQL/SQLite,
    and save embeddings to ChromaDB.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from environment variables.")
        
    # Initialize Gemini client
    genai_client = genai.Client(api_key=api_key)
    
    # Initialize DB & Chroma
    db_conn, db_type = get_db_connection()
    init_db(db_conn, db_type)
    
    chroma_client, chroma_type = get_chroma_client()
    collection = chroma_client.get_or_create_collection(name="rag_chunks")
    
    # Read JSON chunk files
    chunks_dir = r"c:/Users/Dell/RAG/rag_foundation/buoi_05/output/chunks/"
    chunk_files = glob.glob(os.path.join(chunks_dir, "*.json"))
    
    all_chunks = []
    for fpath in chunk_files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    all_chunks.extend(data)
        except Exception:
            pass  # Minimal try/except as per spec
            
    # Process and save each chunk
    for chunk in all_chunks:
        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text", "")
        strategy = chunk.get("strategy", "")
        source = chunk.get("source", "")
        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")
        
        if not chunk_id or not text:
            continue
            
        try:
            # Generate embedding with gemini-embedding-2 (dimension=384)
            response = genai_client.models.embed_content(
                model="gemini-embedding-2",
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=384
                )
            )
            embedding = response.embeddings[0].values
            
            # Save text and metadata to SQL DB
            cur = db_conn.cursor()
            if db_type == "postgres":
                cur.execute("""
                    INSERT INTO chunks (chunk_id, strategy, source, page_start, page_end, text)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        strategy = EXCLUDED.strategy,
                        source = EXCLUDED.source,
                        page_start = EXCLUDED.page_start,
                        page_end = EXCLUDED.page_end,
                        text = EXCLUDED.text
                """, (chunk_id, strategy, source, page_start, page_end, text))
            else:
                cur.execute("""
                    INSERT OR REPLACE INTO chunks (chunk_id, strategy, source, page_start, page_end, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (chunk_id, strategy, source, page_start, page_end, text))
            db_conn.commit()
            
            # Save embedding to ChromaDB
            collection.upsert(
                ids=[chunk_id],
                embeddings=[embedding],
                metadatas=[{
                    "strategy": strategy,
                    "source": source,
                    "page_start": page_start or 0,
                    "page_end": page_end or 0
                }]
            )
        except Exception as e:
            print(f"LOI CHUNK {chunk_id}: {e}")
            
    db_conn.close()

def ask(question, k=3):
    """
    Find relevant chunks, build prompt, and query Gemini for answer.
    If GEMINI_API_KEY is missing, perform keyword-based retrieval without LLM.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    db_conn, db_type = get_db_connection()
    init_db(db_conn, db_type)
    
    retrieved_chunks = []
    
    if not api_key:
        # Fallback keyword retrieval if no Gemini API key
        cur = db_conn.cursor()
        search_pattern = f"%{question}%"
        if db_type == "postgres":
            cur.execute("""
                SELECT chunk_id, strategy, source, page_start, page_end, text 
                FROM chunks 
                WHERE text ILIKE %s 
                LIMIT %s
            """, (search_pattern, k))
        else:
            cur.execute("""
                SELECT chunk_id, strategy, source, page_start, page_end, text 
                FROM chunks 
                WHERE text LIKE ? 
                LIMIT ?
            """, (search_pattern, k))
            
        rows = cur.fetchall()
        for row in rows:
            retrieved_chunks.append({
                "chunk_id": row[0],
                "strategy": row[1],
                "source": row[2],
                "page_start": row[3],
                "page_end": row[4],
                "text": row[5]
            })
        db_conn.close()
        
        return {
            "answer": "Không thể tạo câu trả lời do thiếu GEMINI_API_KEY trong .env. Dưới đây là tài liệu tìm kiếm bằng từ khóa (keyword search):",
            "sources": retrieved_chunks
        }
        
    genai_client = genai.Client(api_key=api_key)
    
    try:
        # Embed question
        response = genai_client.models.embed_content(
            model="gemini-embedding-2",
            contents=question,
            config=types.EmbedContentConfig(
                output_dimensionality=384
            )
        )
        query_embedding = response.embeddings[0].values
        
        # Query ChromaDB
        chroma_client, _ = get_chroma_client()
        collection = chroma_client.get_or_create_collection(name="rag_chunks")
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        retrieved_ids = results["ids"][0] if results and results["ids"] else []
        
        if retrieved_ids:
            cur = db_conn.cursor()
            if db_type == "postgres":
                cur.execute("""
                    SELECT chunk_id, strategy, source, page_start, page_end, text 
                    FROM chunks 
                    WHERE chunk_id = ANY(%s)
                """, (retrieved_ids,))
            else:
                placeholders = ",".join("?" for _ in retrieved_ids)
                cur.execute(f"""
                    SELECT chunk_id, strategy, source, page_start, page_end, text 
                    FROM chunks 
                    WHERE chunk_id IN ({placeholders})
                """, retrieved_ids)
                
            rows = cur.fetchall()
            db_chunks = {}
            for row in rows:
                db_chunks[row[0]] = {
                    "chunk_id": row[0],
                    "strategy": row[1],
                    "source": row[2],
                    "page_start": row[3],
                    "page_end": row[4],
                    "text": row[5]
                }
            
            # Sort retrieved chunks in the order returned by ChromaDB similarity
            for cid in retrieved_ids:
                if cid in db_chunks:
                    retrieved_chunks.append(db_chunks[cid])
    except Exception:
        pass
        
    db_conn.close()
    
    if not retrieved_chunks:
        return {
            "answer": "Không tìm thấy ngữ cảnh phù hợp để trả lời câu hỏi.",
            "sources": []
        }
        
    # Generate answer with Gemini Flash Lite
    try:
        context_str = "\n---\n".join([
            f"Source: {c['source']} (Page: {c['page_start']})\nContent: {c['text']}" 
            for c in retrieved_chunks
        ])
        
        prompt = f"""Bạn là một trợ lý RAG chuyên nghiệp. Hãy trả lời câu hỏi của người dùng dựa trên tài liệu ngữ cảnh được cung cấp dưới đây. Nếu thông tin không có trong ngữ cảnh, hãy tự trả lời bằng kiến thức của bạn và ghi rõ là tài liệu không đề cập thông tin này.

Tài liệu ngữ cảnh:
{context_str}

Câu hỏi: {question}
Trả lời:"""
        
        response = genai_client.models.generate_content(
            model="gemini-flash-lite-latest",
            contents=prompt
        )
        answer = response.text
    except Exception as e:
        answer = f"Lỗi khi gọi mô hình sinh: {str(e)}"
        
    return {
        "answer": answer,
        "sources": retrieved_chunks
    }

def status():
    """Return dictionary with database statistics and connection details."""
    db_conn, db_type = get_db_connection()
    init_db(db_conn, db_type)
    
    chroma_client, chroma_type = get_chroma_client()
    
    doc_count = 0
    chunk_count = 0
    
    try:
        cur = db_conn.cursor()
        cur.execute("SELECT COUNT(DISTINCT source), COUNT(*) FROM chunks")
        row = cur.fetchone()
        if row:
            doc_count = row[0]
            chunk_count = row[1]
    except Exception:
        pass
        
    db_conn.close()
    
    return {
        "db_type": db_type,
        "chroma_type": chroma_type,
        "document_count": doc_count,
        "chunk_count": chunk_count
    }
