import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import ollama
import requests

def check_ollama():
    try:
        r = requests.get("http://localhost:11434/api/version", timeout=2)
        return r.status_code == 200
    except:
        return False


from DocIngest_Chunk import ingest  # your ingestion module


# ============================================================
# CONFIG
# ============================================================

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en"
INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "faiss_metadata.pkl"
TOP_K = 5


# ============================================================
# EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_text(text: str) -> np.ndarray:
    vec = embedder.encode(text, normalize_embeddings=True)
    return np.array(vec, dtype="float32")


# ============================================================
# INDEX BUILDING
# ============================================================

def build_index(inputs):
    """
    inputs: list of file paths or URLs
    """
    all_chunks = []

    for item in inputs:
        print(f"Ingesting: {item}")
        chunks = ingest(item)
        all_chunks.extend(chunks)

    print(f"Total chunks: {len(all_chunks)}")

    # Build embeddings
    print("Embedding chunks...")
    texts = [f"{c['header']}\n{c['content']}" for c in all_chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True)
    vectors = np.array(vectors, dtype="float32")

    dim = vectors.shape[1]
    print(f"Embedding dimension: {dim}")

    # Build FAISS index
    print("Building FAISS index...")
    index = faiss.IndexFlatIP(dim)  # cosine similarity with normalized embeddings
    index.add(vectors)

    # Save index + metadata
    print("Saving index and metadata...")
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    print("Index build complete.")


# ============================================================
# INDEX LOADING
# ============================================================

def load_index():
    if not os.path.exists(INDEX_PATH) or not os.path.exists(METADATA_PATH):
        raise FileNotFoundError("Index or metadata not found. Run build_index() first.")

    index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    return index, metadata


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve(query: str, top_k: int = TOP_K):
    index, metadata = load_index()

    q_vec = embed_text(query).reshape(1, -1)
    scores, indices = index.search(q_vec, top_k)

    retrieved = []
    for i, score in zip(indices[0], scores[0]):
        if i == -1:
            continue
        chunk = metadata[i]
        chunk["score"] = float(score)
        retrieved.append(chunk)

    return retrieved


# ============================================================
# CONTEXT BUILDING
# ============================================================

def build_context(chunks):
    ctx = ""
    for c in chunks:
        ctx += f"### {c.get('header', '')}\n"
        ctx += f"{c.get('content', '')}\n\n"

        # Handle tables safely
        tables = c.get("tables", [])
        for t in tables:
            # Case 1: dict with "table"
            if isinstance(t, dict) and "table" in t:
                rows = t["table"]

            # Case 2: already a list of rows
            elif isinstance(t, list):
                rows = t

            else:
                continue

            ctx += "Table:\n"
            for row in rows:
                # Convert all cells to strings safely
                safe_row = [str(cell) if cell is not None else "" for cell in row]
                ctx += " | ".join(safe_row) + "\n"
            ctx += "\n"


        source = c.get("url", f"PDF page {c.get('page_num', '?')}")
        ctx += f"[Source: {source}]\n\n"

    return ctx.strip()

# ============================================================
# LLM ANSWER GENERATOR (PLACEHOLDER)
# ============================================================

def llm_generate(prompt: str) -> str:
    response = ollama.chat(
        model="phi3:mini",
        messages=[{"role": "user", "content": prompt}],
        options={
            "num_predict": 500, 
            "temperature": 0.2,
            "top_k": 40,
            "top_p": 0.9,
        }
    )
    return response["message"]["content"]


def build_prompt(context: str, query: str) -> str:
    return f"""
You are an engineering documentation assistant.

Use ONLY the context below to answer the question.
If the answer is not in the context, say:
"The documentation provided does not contain this information."

Context:
{context}

Question:
{query}

Answer with clear steps and include source references.
"""


# ============================================================
# FULL RAG PIPELINE
# ============================================================

def rag(query: str, top_k: int = TOP_K) -> str:
    if not check_ollama():
        return "Ollama is not running."

    else:
        print("Ollama is running.")

    print(f"Retrieving top {top_k} chunks for query: {query}")
    chunks = retrieve(query, top_k=top_k)
    print(f"Retrieved {len(chunks)} chunks.")
    context = build_context(chunks)
    print("Built context for LLM.")
    prompt = build_prompt(context, query)
    print("Sending prompt to LLM...")
    answer = llm_generate(prompt)
    return answer


# ============================================================
# CLI ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        # Example usage:
        # python rag_pipeline.py build https://www.pjrc.com/store/teensy41.html mydoc.pdf
        inputs = sys.argv[2:]
        build_index(inputs)
    else:
        # Interactive query
        print("RAG CLI. Type a question, or 'exit' to quit.")
        while True:
            q = input("\nQuestion: ").strip()
            if q.lower() in ["exit", "quit"]:
                break
            ans = rag(q)
            print("\nAnswer:\n", ans)

        # Cleanup after loop ends
        if os.path.exists(INDEX_PATH):
            os.remove(INDEX_PATH)
        if os.path.exists(METADATA_PATH):
            os.remove(METADATA_PATH)

        print("Index and metadata deleted.")
