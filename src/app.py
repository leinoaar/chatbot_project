# src/app.py
import sys
from pathlib import Path
import os
from dotenv import load_dotenv
import streamlit as st
from openai import OpenAI
from src.core import ROOT, get_collection, retrieve_context, make_messages

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

load_dotenv(dotenv_path=ROOT / ".env", override=False)

st.set_page_config(page_title="RAG Chatbot")
st.title("RAG Chatbot (Chat with Your Data)")
st.caption("Embeddings: FastEmbed (paraphrase-multilingual-MiniLM-L12-v2) · Retrieval: ChromaDB · LLM: OpenAI GPT-5-mini")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
    dialect = st.selectbox(
        "Dialect for answers",
        ["No dialect", "Turku dialect", "Savo dialect", "Helsinki slang"],
        index=0
    )
    st.markdown("---")
    st.markdown("1) Add files to `data/`\n2) Run: `python -m src.ingest`\n3) Ask here.")
    if not api_key:
        st.warning("No OpenAI API key detected. Add it here or create a `.env` in project root.")

try:
    collection = get_collection(allow_reset=False)
except Exception as e:
    st.error(f"Could not open vector DB. Have you run ingest? Error: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_query = st.chat_input("Ask a question about your documents...")
if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    try:
        ret = retrieve_context(collection, user_query, n_results=5)
        messages = make_messages(user_query, dialect, ret["context"])
    except Exception as e:
        st.error(f"Retrieval failed: {e}")
        st.stop()

    if not api_key:
        answer = "I don't have access to an OpenAI API key. Please add one in the sidebar or `.env`."
    else:
        try:
            oa = OpenAI(api_key=api_key)
            resp = oa.chat.completions.create(model="gpt-5-mini", messages=messages)
            answer = resp.choices[0].message.content
        except Exception as e:
            answer = f"OpenAI call failed: {e}"

    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
