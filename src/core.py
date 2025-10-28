# src/core.py
import os
from pathlib import Path
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
DB_DIR = ROOT / "vectorstore"
COLLECTION_NAME = "docs"

DEFAULT_CHROMA_SETTINGS = Settings(
    allow_reset=False,             
    anonymized_telemetry=False     
)

_client = None
_collection = None

class FastEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self.model = TextEmbedding(model_name)

    def name(self) -> str:
        return f"fastembed:{self.model_name}"

    def embed_documents(self, docs):
        return [vec.tolist() for vec in self.model.embed(docs)]

    def embed_query(self, input):
        if isinstance(input, str):
            batch, single = [input], True
        else:
            batch, single = list(input), False
        it = self.model.query_embed(batch) if hasattr(self.model, "query_embed") else self.model.embed(batch)
        vecs = [v.tolist() for v in it]
        return vecs[0] if single else vecs

    def __call__(self, input):
        return self.embed_documents(input)

def _read(rel_path: str) -> str:
    return (ROOT / rel_path).read_text(encoding="utf-8")

def build_dialect_instruction(dialect: str) -> str:
    base = (
        "Perusta vastauksesi VAIN annettuun kontekstiin. "
        "Älä lisää lähdeviitteitä tai [Context X] -merkintöjä. "
        "Jos tieto ei riitä, sano selvästi ettet tiedä varmasti."
    )
    if dialect == "Turku dialect":
        return base + "\n\n" + _read("data/prompts/turku_guidelines.md") + "\n\n### Esimerkkikeskustelu:\n" + _read("data/prompts/turku_example.txt")
    if dialect == "Savo dialect":
        return base + "\n\n" + _read("data/prompts/savo_guidelines.md") + "\n\n### Esimerkkikeskustelu:\n" + _read("data/prompts/savo_example.txt")
    if dialect == "Helsinki slang":
        return base + "\n\n" + _read("data/prompts/stadi_guidelines.md") + "\n\n### Esimerkkikeskustelu:\n" + _read("data/prompts/stadi_example.txt")
    return base + "\n\nKirjoita selkeää yleiskieltä."

def get_collection(allow_reset: bool = False):
    global _client, _collection
    if _collection is not None:
        return _collection
    _client = chromadb.PersistentClient(
        path=str(DB_DIR),
        settings=DEFAULT_CHROMA_SETTINGS
    )
    embedding_fn = FastEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )
    return _collection
def retrieve_context(collection, query: str, n_results: int = 5) -> Dict[str, Any]:
    res = collection.query(query_texts=[query], n_results=n_results)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    blocks = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        src = meta.get("source", "unknown")
        idx = meta.get("chunk_index", i)
        blocks.append(f"[Context {i+1} | {src} | chunk {idx}]\n{doc}")
    ctx = "\n\n".join(blocks) if blocks else "NO_CONTEXT_FOUND"
    return {"context": ctx, "documents": docs, "metadatas": metas}

def make_messages(query: str, dialect: str, context: str) -> list[dict]:
    instruction = build_dialect_instruction(dialect)
    system_prompt = "Olet avulias ja tarkka assistentti. Kirjoitat aina suomeksi. " + instruction
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Hyödynnä tätä kontekstia sisäisesti, älä näytä viitteitä:\n{context}\n\n"
                f"Kysymys: {query}\n"
                "Pidä **täsmällinen sisältö**, mutta käytä valittua tyyliä täysillä."
            ),
        },
    ]
