import os
from pathlib import Path
import json
import httpx
import streamlit as st

# --- Config ---
BASE_URL_DEFAULT = "http://127.0.0.1:8000"
DOCS_DIR = Path("./documents")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

env_api_key = os.getenv("APP_API_KEY", "")

st.set_page_config(page_title="Agentic RAG UI", layout="wide")
st.title("🔎 Agentic RAG — Ingest & Ask (Groq + Chroma)")

with st.sidebar:
    st.header("Settings")
    base_url = st.text_input("API base URL", value=BASE_URL_DEFAULT)
    api_key = st.text_input("X-API-Key", value=env_api_key, type="password", help="Must match APP_API_KEY on the server")
    collection = st.text_input("Collection", value="docs")
    candidates = st.number_input("Candidates (first pass)", min_value=1, max_value=50, value=int(os.getenv("RERANK_CANDIDATES", "12")))
    top_k = st.number_input("Top K (final)", min_value=1, max_value=10, value=int(os.getenv("RERANK_TOP_K", "4")))
    use_reranker = st.checkbox("Use reranker", value=True)
    st.caption("Tip: keep the Streamlit sidebar open for controls.")

client = httpx.Client(timeout=30.0, headers={"X-API-Key": api_key} if api_key else {})

# --- Section 1: Upload & Ingest ---
st.subheader("1) Upload & Ingest")
files = st.file_uploader("Drop .txt or .md files here", type=["txt", "md"], accept_multiple_files=True)
col1, col2 = st.columns([1, 3])

with col1:
    if st.button("Save files"):
        saved = []
        for f in files or []:
            out_path = DOCS_DIR / f.name
            out_path.write_bytes(f.read())
            saved.append(out_path.name)
        st.success(f"Saved {len(saved)} file(s): {', '.join(saved) if saved else '—'}")

with col2:
    if st.button("Ingest folder"):
        try:
            payload = {"paths": [str(DOCS_DIR)], "collection": collection}
            r = client.post(f"{base_url}/rag/ingest", json=payload)
            if r.status_code == 200:
                st.success(r.json())
            else:
                st.error(f"Ingest failed: {r.status_code} {r.text}")
        except Exception as e:
            st.exception(e)

st.divider()

# --- Section 2: Ask ---
st.subheader("2) Ask")
question = st.text_area("Your question", placeholder="Ask something from the uploaded docs...")

if st.button("Ask"):
    if not question.strip():
        st.warning("Type a question first.")
    elif not api_key:
        st.warning("Enter X-API-Key in the sidebar.")
    else:
        try:
            payload = {
                "question": question.strip(),
                "collection": collection,
                "candidates": int(candidates),
                "top_k": int(top_k),
                "use_reranker": bool(use_reranker),
            }
            r = client.post(f"{base_url}/rag/ask", json=payload)
            if r.status_code != 200:
                st.error(f"Ask failed: {r.status_code} {r.text}")
            else:
                data = r.json()
                st.markdown("### ✅ Answer")
                st.write(data.get("answer", ""))

                st.markdown("### 📎 Citations")
                st.code(data.get("citations", "").strip())

                st.markdown("### 🔍 Sources (expand)")
                for s in data.get("sources", []):
                    label = f"{s.get('source','?')} • score={round(s.get('score', 0.0), 3)} • chunk#{s.get('chunk_index')}"
                    with st.expander(label):
                        st.write(s.get("preview", ""))
        except Exception as e:
            st.exception(e)

st.caption("Pro tip: Click 'Save files' → 'Ingest folder' → then 'Ask'.")
