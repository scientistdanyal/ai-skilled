# src/retrieval/chroma_store.py
import os
import uuid
from typing import List, Dict, Any, Iterable

from chromadb import PersistentClient
from chromadb.config import Settings  # ⬅ add this
from langchain_huggingface import HuggingFaceEmbeddings  # ⬅ new import

CHROMA_DIR = os.getenv("CHROMA_DIR", "./data/chroma")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_client = PersistentClient(
    path=CHROMA_DIR,
    settings=Settings(anonymized_telemetry=False)  # ⬅ disable telemetry cleanly
)
_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def get_collection(name: str = "docs"):
    return _client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )

def embed(texts: List[str]) -> List[List[float]]:
    return _embeddings.embed_documents(texts)

def upsert_chunks(collection_name: str, chunks: Iterable[Dict[str, Any]]) -> int:
    col = get_collection(collection_name)
    ids, docs, metas = [], [], []
    for ch in chunks:
        cid = ch.get("id") or str(uuid.uuid4())
        ids.append(cid)
        docs.append(ch["text"])
        metas.append({k: v for k, v in ch.items() if k not in ("id", "text")})
    vecs = embed(docs)
    col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vecs)
    return len(ids)

def query(collection_name: str, text: str, k: int = 4):
    col = get_collection(collection_name)
    res = col.query(query_texts=[text], n_results=k, include=["documents", "metadatas", "distances"])
    out = []
    if res and res["ids"]:
        for i in range(len(res["ids"][0])):
            out.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "score": res["distances"][0][i],
            })
    return out



def delete_by_sources(collection_name: str, sources: List[str]) -> int:
    col = get_collection(collection_name)
    total = 0
    # Chroma doesn't guarantee $in across all backends; be explicit
    for src in sources:
        before = col.count()
        col.delete(where={"source_file": src})
        after = col.count()
        total += max(0, before - after)
    return total

def drop_collection(collection_name: str) -> None:
    _client.delete_collection(name=collection_name)