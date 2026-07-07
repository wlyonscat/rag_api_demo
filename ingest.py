#!/usr/bin/env python3
"""Ingest PDF and text documents into PostgreSQL + pgvector."""

import argparse
import logging
from pathlib import Path

from app.chunking import sliding_window
from app.config import get_settings
from app.db import content_hash, ensure_schema, session_scope, upsert_chunks
from app.embeddings import embed_texts
from app.loaders import iter_documents, load_document

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def ingest_folder(folder: Path, batch_size: int = 32) -> dict[str, int]:
    settings = get_settings()
    ensure_schema()

    files = iter_documents(folder)
    stats = {"files": 0, "chunks": 0}

    for path in files:
        logger.info("Processing %s", path.name)
        text = load_document(path)
        chunks = sliding_window(
            text,
            window_size=settings.chunk_size,
            overlap_size=settings.chunk_overlap,
        )
        if not chunks:
            logger.warning("No text extracted from %s", path.name)
            continue

        source_path = str(path.resolve())
        source_name = path.name
        rows: list[dict] = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectors = embed_texts([c.text for c in batch])

            for chunk, vector in zip(batch, vectors):
                rows.append(
                    {
                        "content_hash": content_hash(
                            source_path, chunk.chunk_index, chunk.start_offset, chunk.text
                        ),
                        "source_path": source_path,
                        "source_name": source_name,
                        "chunk_index": chunk.chunk_index,
                        "start_offset": chunk.start_offset,
                        "content": chunk.text,
                        "embedding": vector,
                    }
                )

        with session_scope() as session:
            written = upsert_chunks(session, rows)

        stats["files"] += 1
        stats["chunks"] += written
        logger.info("Upserted %d chunks from %s", written, path.name)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into pgvector.")
    parser.add_argument(
        "folder",
        nargs="?",
        default="data/samples",
        help="Folder containing PDF and .txt files (default: data/samples)",
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    stats = ingest_folder(folder)
    logger.info(
        "Done. Ingested %d file(s), %d chunk(s). Re-runs are idempotent.",
        stats["files"],
        stats["chunks"],
    )


if __name__ == "__main__":
    main()
