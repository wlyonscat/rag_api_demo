import hashlib
from contextlib import contextmanager
from typing import Generator, Iterable

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, Integer, String, Text, create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    source_name: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(1536), nullable=False)
    created_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now())


def content_hash(source_path: str, chunk_index: int, start_offset: int, content: str) -> str:
    payload = f"{source_path}|{chunk_index}|{start_offset}|{content}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_engine():
    settings = get_settings()
    return create_engine(settings.database_url, pool_pre_ping=True)


def get_session_factory():
    return sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def ensure_schema() -> None:
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    Base.metadata.create_all(engine)


def upsert_chunks(session: Session, rows: Iterable[dict]) -> int:
    """Insert or update chunks by content_hash. Returns number of rows written."""
    written = 0
    for row in rows:
        stmt = (
            insert(DocumentChunk)
            .values(**row)
            .on_conflict_do_update(
                index_elements=[DocumentChunk.content_hash],
                set_={
                    "content": row["content"],
                    "embedding": row["embedding"],
                    "source_name": row["source_name"],
                },
            )
        )
        session.execute(stmt)
        written += 1
    return written


def similarity_search(
    session: Session,
    query_embedding: list[float],
    top_k: int,
) -> list[tuple[DocumentChunk, float]]:
    distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    score = (1 - distance).label("score")

    stmt = select(DocumentChunk, score).order_by(distance).limit(top_k)
    rows = session.execute(stmt).all()
    return [(chunk, float(similarity)) for chunk, similarity in rows]
