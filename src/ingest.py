# src/ingest.py
import os, uuid
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm
import chromadb
from chromadb.config import Settings
from PyPDF2 import PdfReader

from .core import DB_DIR, COLLECTION_NAME, FastEmbedder, get_collection, DEFAULT_CHROMA_SETTINGS, ROOT

DATA_DIR = ROOT / "data"

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 5_000_000
MAX_CHUNKS     = 10_000

def read_txt_md(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        return "\n".join([(page.extract_text() or "") for page in reader.pages])
    except Exception as e:
        print(f"[WARN] Failed to read PDF {path}: {e}")
        return ""

def load_documents(data_dir: Path) -> List[Tuple[str, str, str]]:
    docs = []
    for p in data_dir.rglob("*"):
        if not p.is_file(): continue
        if p.suffix.lower() not in {".txt", ".md", ".pdf"}: continue
        try:
            size = p.stat().st_size
        except Exception:
            continue
        if size > MAX_FILE_BYTES:
            print(f"[WARN] Skipping big file (>20MB): {p.name} ({size} bytes)")
            continue
        content = read_txt_md(p) if p.suffix.lower() in {".txt", ".md"} else read_pdf(p)
        content = (content or "").strip()
        if not content: continue
        if len(content) > MAX_TEXT_CHARS:
            print(f"[WARN] Skipping very large text: {p.name} ({len(content)} chars)")
            continue
        doc_id = f"{p.stem}-{uuid.uuid4().hex[:8]}"
        docs.append((doc_id, content, str(p)))
    return docs

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    chunks, n, start = [], len(text), 0
    step = max(chunk_size - overlap, 1)
    while start < n and len(chunks) < MAX_CHUNKS:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        start += step
    if len(chunks) >= MAX_CHUNKS:
        print(f"[WARN] Reached MAX_CHUNKS={MAX_CHUNKS}. Truncated remaining text.")
    return chunks

def main():
    print(f"Loading documents from: {DATA_DIR}")
    docs = load_documents(DATA_DIR)
    if not docs:
        print("No documents found.")
        return

    os.makedirs(DB_DIR, exist_ok=True)

    collection = get_collection()  

    total_chunks = 0
    for doc_id, content, src in tqdm(docs, total=len(docs)):
        chunks = chunk_text(content, chunk_size=1000, overlap=200)
        ids = [f"{doc_id}-chunk-{i}" for i in range(len(chunks))]
        metadatas = [{"source": src, "chunk_index": i} for i in range(len(chunks))]
        collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        total_chunks += len(chunks)
    print(f"Ingested {len(docs)} documents, {total_chunks} chunks.")
    print(f"Vector DB location: {DB_DIR}")

if __name__ == "__main__":
    main()
