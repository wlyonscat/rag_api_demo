import logging
import time

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.db import ensure_schema
from app.models import ChatRequest, ChatResponse
from app.rag import chat

logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG API Demo",
    description="Retrieval-augmented generation over PDF and text documents.",
    version="1.0.0",
)


@app.on_event("startup")
def on_startup() -> None:
    ensure_schema()
    logger.info("Database schema ready.")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    start = time.perf_counter()
    try:
        response = chat(request.question, top_k=request.top_k)
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        elapsed = time.perf_counter() - start
        logger.info("POST /chat completed in %.3fs", elapsed)

    return response


@app.get("/")
def root() -> dict[str, str]:
    settings = get_settings()
    return {
        "message": "RAG API Demo",
        "docs": "/docs",
        "chat": "POST /chat",
        "embedding_model": settings.openai_embedding_model,
        "chat_model": settings.openai_chat_model,
    }
