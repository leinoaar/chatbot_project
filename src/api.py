# src/api.py
import os
from src.core import ROOT, get_collection, retrieve_context, make_messages
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI
from .core import get_collection, retrieve_context, make_messages, ROOT
from .ingest import main as run_ingest  

load_dotenv(dotenv_path=ROOT / ".env", override=False)

app = FastAPI(title="RAG Chatbot API", version="1.0.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str = Field(..., description="Käyttäjän kysymys")
    dialect: str = Field("No dialect", description="No dialect / Turku dialect / Savo dialect / Helsinki slang")
    top_k: int = Field(5, ge=1, le=20, description="Kuinka monta kontekstipalaa haetaan")
    api_key: Optional[str] = Field(None, description="OpenAI API Key")

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]

@app.post("/ingest")
def ingest():
    
    try:
        run_ingest()
        return {"status": "ingested"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        collection = get_collection(allow_reset=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector DB error: {e}")

    try:
        ret = retrieve_context(collection, req.query, n_results=req.top_k)
        messages = make_messages(req.query, req.dialect, ret["context"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    api_key = req.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=400, detail="Missing OpenAI API key (pass api_key or set OPENAI_API_KEY).")

    try:
        oa = OpenAI(api_key=api_key)
        resp = oa.chat.completions.create(model="gpt-5-mini", messages=messages)
        answer = resp.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI call failed: {e}")

    sources = []
    for meta in ret["metadatas"]:
        sources.append({"source": meta.get("source", "unknown"), "chunk_index": meta.get("chunk_index", None)})

    return QueryResponse(answer=answer, sources=sources)
