import os
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, constr
from dotenv import load_dotenv

from src.retrieval.ingest import ingest
from src.retrieval.chroma_store import query, delete_by_sources, drop_collection
from src.retrieval.rerank import rerank
from src.llm.groq_client import chat as groq_chat

load_dotenv()
router = APIRouter(prefix="/rag", tags=["RAG"])


def require_api_key(request: Request):
    sent = request.headers.get("X-API-Key", "")
    expect = os.getenv("APP_API_KEY", "")
    if not expect:
        raise HTTPException(status_code=500, detail="Server missing APP_API_KEY")
    if sent != expect:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class IngestRequest(BaseModel):
    paths: List[str] = Field(default_factory=lambda: ["./documents"])
    collection: str = "docs"


class IngestResponse(BaseModel):
    indexed_chunks: int


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
def rag_ingest(req: IngestRequest):
    count = ingest(req.paths, req.collection)
    return IngestResponse(indexed_chunks=count)


class AskRequest(BaseModel):
    question: constr(strip_whitespace=True, min_length=3, max_length=2000)
    collection: str = "docs"
    candidates: int = Field(default=int(os.getenv("RERANK_CANDIDATES", "12")), ge=1, le=50)
    top_k: int = Field(default=int(os.getenv("RERANK_TOP_K", "4")), ge=1, le=10)
    use_reranker: bool = True


class Source(BaseModel):
    id: str
    source: Optional[str] = None
    score: Optional[float] = None
    text_preview: Optional[str] = None
    chunk_index: Optional[int] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    citations: str


SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer using ONLY the provided context.\n"
    "If the answer is not in the context, say: 'I do not know from the provided documents.'\n"
    "Cite sources by filename."
)


def build_context(sims: List[dict]) -> str:
    parts = []
    for idx, s in enumerate(sims, start=1):
        src = (s.get("metadata") or {}).get("source_file") or (s.get("metadata") or {}).get("source") or "unknown"
        txt = s.get("text", "")[:1000]
        parts.append(f"[{idx}:{src}] {txt}")
    return "\n\n".join(parts)


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
def rag_ask(req: AskRequest):
    sims_raw = query(req.collection, req.question, k=req.candidates)
    sims = (
        rerank(req.question, sims_raw, top_k=req.top_k)
        if req.use_reranker and len(sims_raw) > req.top_k
        else sims_raw[: req.top_k]
    )

    context = build_context(sims)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"},
    ]
    answer = groq_chat(messages, temperature=0.1).strip()

    src_lines = []
    sources: List[Source] = []
    for idx, s in enumerate(sims, start=1):
        m = s.get("metadata") or {}
        src_name = m.get("source_file", m.get("source", "?"))
        score = s.get("rerank_score", s.get("score"))
        src_lines.append(f"{idx}. {src_name}#chunk{m.get('chunk_index', 0)} (score={score})")
        sources.append(
            Source(
                id=s["id"],
                source=src_name,
                score=score,
                text_preview=s.get("text", "")[:200],
                chunk_index=m.get("chunk_index"),
            )
        )

    return AskResponse(answer=answer, sources=sources, citations="Sources:\n" + "\n".join(src_lines))


class DeleteRequest(BaseModel):
    collection: str = "docs"
    sources: Optional[List[str]] = None
    drop: bool = False


class DeleteResponse(BaseModel):
    deleted: int = 0
    dropped: bool = False


@router.post("/delete", response_model=DeleteResponse, dependencies=[Depends(require_api_key)])
def rag_delete(req: DeleteRequest):
    if req.drop:
        drop_collection(req.collection)
        return DeleteResponse(deleted=0, dropped=True)
    if not req.sources:
        raise HTTPException(status_code=400, detail="Provide sources[] or set drop=true")
    deleted = delete_by_sources(req.collection, req.sources)
    return DeleteResponse(deleted=deleted, dropped=False)
