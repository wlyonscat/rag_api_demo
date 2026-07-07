from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.db import session_scope, similarity_search
from app.embeddings import embed_query, get_chat_model
from app.models import ChatResponse, SourceChunk

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using only the provided context.
If the answer is not in the context, say you do not have enough information.
Be concise and factual. Cite source filenames when relevant."""


def _format_context(sources: list[SourceChunk]) -> str:
    blocks = []
    for i, source in enumerate(sources, start=1):
        blocks.append(
            f"[Source {i}: {source.source_name}]\n{source.content}"
        )
    return "\n\n".join(blocks)


def retrieve_sources(question: str, top_k: int) -> list[SourceChunk]:
    query_vector = embed_query(question)
    with session_scope() as session:
        hits = similarity_search(session, query_vector, top_k=top_k)

    return [
        SourceChunk(
            source_name=chunk.source_name,
            source_path=chunk.source_path,
            chunk_index=chunk.chunk_index,
            start_offset=chunk.start_offset,
            content=chunk.content,
            score=round(score, 4),
        )
        for chunk, score in hits
    ]


def generate_answer(question: str, sources: list[SourceChunk]) -> str:
    if not sources:
        return "I could not find relevant information in the knowledge base."

    context = _format_context(sources)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Context:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            )
        ),
    ]
    response = get_chat_model().invoke(messages)
    return response.content.strip()


def chat(question: str, top_k: int | None = None) -> ChatResponse:
    settings = get_settings()
    k = top_k or settings.top_k
    sources = retrieve_sources(question, top_k=k)
    answer = generate_answer(question, sources)

    return ChatResponse(
        answer=answer,
        sources=sources,
        model=settings.openai_chat_model,
        retrieved_at=datetime.now(timezone.utc),
    )
