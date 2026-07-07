# RAG API Demo

A production-style **Retrieval-Augmented Generation (RAG)** service built with FastAPI, PostgreSQL + pgvector, and LangChain.

This is a clean, portfolio-ready reference implementation distilled from a larger document-QA system. It keeps the core technical patterns — sliding-window chunking, vector similarity search, structured `/chat` responses with source citations — without proprietary infrastructure.

## Features

- **Ingestion script** — load a folder of PDF and `.txt` files, chunk, embed, and upsert into pgvector
- **Idempotent ingestion** — content-hash upserts; safe to re-run
- **HNSW index** — cosine similarity search via pgvector
- **`POST /chat`** — retrieve top-k chunks, answer with LangChain + OpenAI, return sources
- **Pydantic models** — typed request/response schemas
- **Env-based config** — no hardcoded secrets
- **docker-compose** — one command to start Postgres + API

## Architecture

```
Documents (PDF/txt)
       │
       ▼
  ingest.py ──► chunk ──► embed ──► PostgreSQL + pgvector
                                           │
User question ──► POST /chat ──► cosine search ──► LangChain LLM ──► answer + sources
```

## Quick start (~15 minutes)

### 1. Clone and configure

```bash
cd rag-api-demo
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

### 2. Start services

```bash
docker compose up --build
```

Postgres starts with the `vector` extension and schema pre-created via `scripts/init-db.sql`.

### 3. Ingest sample documents

In a second terminal (with a local venv, or exec into the API container):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ingest.py data/samples
```

Or inside Docker:

```bash
docker compose exec api python ingest.py data/samples
```

### 4. Ask a question

```bash
curl -s http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?"}' | jq
```

Interactive API docs: http://localhost:8000/docs

## API

### `POST /chat`

**Request**

```json
{
  "question": "How does chunking work?",
  "top_k": 5
}
```

**Response**

```json
{
  "answer": "...",
  "sources": [
    {
      "source_name": "rag_overview.txt",
      "source_path": "/app/data/samples/rag_overview.txt",
      "chunk_index": 0,
      "start_offset": 0,
      "content": "...",
      "score": 0.87
    }
  ],
  "model": "gpt-4o-mini",
  "retrieved_at": "2026-07-07T12:00:00Z"
}
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+psycopg://rag:rag@localhost:5432/rag` | Postgres connection |
| `OPENAI_API_KEY` | — | Required |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model |
| `CHUNK_SIZE` | `2048` | Characters per chunk |
| `CHUNK_OVERLAP` | `128` | Overlap between chunks |
| `TOP_K` | `5` | Default retrieval count |

## Project layout

```
rag-api-demo/
├── app/
│   ├── main.py          # FastAPI app + /chat endpoint
│   ├── rag.py           # Retrieval + LangChain answer generation
│   ├── db.py            # SQLAlchemy models, pgvector search, upsert
│   ├── chunking.py      # Sliding-window chunker
│   ├── loaders.py       # PDF / text loaders
│   ├── embeddings.py    # OpenAI embeddings
│   ├── models.py        # Pydantic schemas
│   └── config.py        # pydantic-settings
├── ingest.py            # CLI ingestion script
├── scripts/init-db.sql  # pgvector extension + schema + HNSW index
├── data/samples/        # Sample documents
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Local development (without Docker API)

```bash
docker compose up postgres -d
cp .env.example .env
pip install -r requirements.txt
python ingest.py data/samples
uvicorn app.main:app --reload
```

## Design notes

**Chunking** — sliding window with word-boundary alignment and configurable overlap, matching patterns used in production document pipelines.

**Idempotency** — `content_hash = SHA256(source_path | chunk_index | start_offset | content)` with `ON CONFLICT DO UPDATE`.

**Retrieval** — pgvector cosine distance; score reported as `1 - distance`.

**LLM** — LangChain `ChatOpenAI` with a strict system prompt to answer only from retrieved context.

## License

MIT — see [LICENSE](LICENSE).

---

William Lyons
