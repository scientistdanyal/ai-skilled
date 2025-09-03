# src/app/main.py
import uuid
from typing import List, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.llm.groq_client import chat as groq_chat
from src.app.logger import app_logger
from src.app.routes_rag import router as rag_router  # import is fine here

app = FastAPI(title="Agentic RAG (Groq) - Hello API", version="0.1.0")

# mount routers AFTER app is created
app.include_router(rag_router)

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(default_factory=list)

class ChatResponse(BaseModel):
    reply: str

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    app_logger.info(f"Incoming {request.method} {request.url}", request_id=request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")
    try:
        reply = groq_chat([m.model_dump() for m in req.messages])
        app_logger.info("Chat success", request_id="chat")
        return ChatResponse(reply=reply)
    except Exception as e:
        app_logger.error(f"LLM error: {e}", request_id="chat")
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")
