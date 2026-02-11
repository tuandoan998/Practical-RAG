# Production-Ready Practical RAG System

> A production-ready, local-first RAG system using Docling for high-fidelity parsing and FastAPI/Streamlit for professional deployment.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Architecture](#architecture)
- [Development](#development)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)

---

## Features

| Feature | Description |
|---------|-------------|
| **Multi-format Ingestion** | PDF, DOCX, PPTX, XLSX support via Docling |
| **Semantic Search** | ChromaDB vector store with OpenAI embeddings |
| **LLM Generation** | GPT-4o-mini for context-aware answers |
| **Type-Safe Config** | Pydantic Settings with environment validation |
| **Structured Logging** | JSON logging for production observability |
| **Dependency Injection** | Clean service architecture for testability |


### Future Features
- [ ] Hybrid Search: Semantic + keyword search (BM25) with reciprocal rank fusion
- [ ] Add reranking with cross-encoders
- [ ] Agentic RAG: Reasoning agent integrated with retrieval
- [ ] Implement streaming responses
- [ ] Add evaluation metrics (RAGAS)
- [ ] Multi-tenancy support
- [ ] Query Analyzer: intent detection, keyword extraction
- [ ] Query Optimizer: expansion, rewriting, stop word removal

---

## Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key
- Conda (recommended) or pip

### 1. Clone & Setup Environment

```bash
# Clone repository
git clone <repository-url>
cd qa_agent

# Create conda environment
conda create -n llm-rag-dev python=3.10 -y
conda activate llm-rag-dev

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy template
cp .env.example .env

# Edit with your API key
nano .env
```

**Required variables:**

```env
OPENAI_API_KEY=sk-your-key-here
```

### 3. Ingest Documents

```bash
# Place PDFs in data/tech_books/
mkdir -p data/tech_books
cp /path/to/your/books/*.pdf data/tech_books/

# Run ingestion
cd src && python -m scripts.ingest_books
```

### 4. Start the API

```bash
cd src && uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Verify:**
```bash
curl http://localhost:8000/health/
# {"status":"ok"}
```

---

## Configuration

All configuration is centralized in `src/config/settings.py` using Pydantic Settings.

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | **Required** |
| `OPENAI_MODEL` | Model for generation | `gpt-4o-mini` |
| `OPENAI_TEMPERATURE` | Response randomness | `0.2` |
| `OPENAI_MAX_TOKENS` | Max response tokens | `800` |
| `CHROMA_PERSIST_DIR` | ChromaDB storage path | `data/chroma_db` |
| `CHROMA_COLLECTION_NAME` | Collection name | `tech_books` |
| `EMBEDDING_MODEL_NAME` | Embedding model | `text-embedding-3-large` |
| `RETRIEVAL_DEFAULT_TOP_K` | Default results | `5` |
| `RETRIEVAL_MAX_TOP_K` | Maximum results | `20` |
| `DEBUG` | Enable debug logging | `false` |

### Example .env

```env
# Required
OPENAI_API_KEY=sk-proj-xxx

# Optional overrides
OPENAI_MODEL=gpt-4o
OPENAI_MAX_TOKENS=1000
DEBUG=true
```

---

## API Reference

### Health Check

```bash
GET /health/
```

**Response:** `{"status": "ok"}`

### Query Documents

```bash
POST /query/
Content-Type: application/json

{
  "question": "What is the attention mechanism?",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "The attention mechanism allows models to focus on relevant parts...",
  "model": "gpt-4o-mini",
  "tokens_used": 450
}
```

### Ingest Chunks

```bash
POST /ingest/
Content-Type: application/json

{
  "document_id": "ml_handbook",
  "chunks": ["Chapter 1: Introduction...", "Chapter 2: Neural Networks..."]
}
```

**Response:**
```json
{
  "status": "INGESTED",
  "chunks": 2
}
```

### Interactive Docs

Visit `http://localhost:8000/docs` for Swagger UI.

---

## Architecture

### System Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           User Interfaces                              │
│   ┌─────────────────────────────┐   ┌──────────────────────────────┐   │
│   │      Streamlit UI (:8501)   │   │    FastAPI REST API (:8000)  │   │
│   │  ┌─────────┐ ┌───────────┐  │   │  ┌────────┐ ┌──────┐ ┌────┐ │   │
│   │  │Documents│ │   Chat    │  │   │  │/health │ │/query│ │/in-│ │   │
│   │  │  Tab    │ │   Tab     │  │   │  │        │ │/chat │ │gest│ │   │
│   │  └────┬────┘ └─────┬─────┘  │   │  └────────┘ └──┬───┘ └──┬─┘ │   │
│   └───────┼────────────┼────────┘   └────────────────┼────────┼───┘   │
└───────────┼────────────┼─────────────────────────────┼────────┼───────┘
            │            │                             │        │
            ▼            ▼                             ▼        ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                          Service Layer                                 │
│                                                                        │
│   ┌──────────────┐  ┌──────────────────┐  ┌────────────────────────┐   │
│   │  LLMService  │  │ RetrievalService │  │   DoclingIngestor      │   │
│   │  (generate)  │  │   (retrieve)     │  │   (parse & chunk)      │   │
│   └──────┬───────┘  └────────┬─────────┘  └───────────┬────────────┘   │
│          │                   │                        │                │
│          │           ┌───────┴────────┐               │                │
│          │           │    Embedder    │◄──────────────┘                │
│          │           │ (embed_texts)  │                                │
│          │           └───────┬────────┘                                │
└──────────┼───────────────────┼────────────────────────────────────────-─┘
           │                   │
           ▼                   ▼
┌────────────────┐   ┌──────────────────────────────┐
│   OpenAI API   │   │       ChromaDB               │
│  ┌───────────┐ │   │  ┌────────────────────────┐  │
│  │GPT-4o-mini│ │   │  │ ChromaVectorStore      │  │
│  │(chat)     │ │   │  │  → PersistentClient    │  │
│  ├───────────┤ │   │  │  → Collection          │  │
│  │text-embed-│ │   │  │  → similarity search   │  │
│  │ding-3-sm  │ │   │  └────────────────────────┘  │
│  │(embedding)│ │   │  ┌────────────────────────┐  │
│  └───────────┘ │   │  │ VectorIndexer          │  │
│                │   │  │  → index_chunks        │  │
│                │   │  │  → file_exists (dedup) │  │
│                │   │  └────────────────────────┘  │
└────────────────┘   └──────────────────────────────┘
```

### Data Flow

**Query Flow** — User asks a question:

```
Question ──► Embedder ──► ChromaDB (similarity search) ──► Top-K Chunks
                                                              │
            Answer  ◄── LLMService ◄── Prompt + Context ◄─────┘
```

**Ingestion Flow** — User uploads a document:

```
File Upload ──► DoclingIngestor ──► Parse & Chunk ──► Embedder ──► ChromaDB
                   │                                               (persist)
                   ├─ PDF  (PdfPipelineOptions)
                   ├─ DOCX (WordFormatOption)
                   ├─ PPTX (PowerpointFormatOption + PageChunker)
                   └─ XLSX (ExcelFormatOption + DictTableSerializer)
```

### Layered Architecture

| Layer | Modules | Responsibility |
|-------|---------|----------------|
| **Presentation** | `api/routes/`, `streamlit_app.py` | HTTP endpoints, UI rendering |
| **Dependency Injection** | `api/deps.py` | Singleton service wiring via FastAPI `Depends` |
| **Application Services** | `llm/service.py`, `retrieval/retriever.py` | Business logic orchestration |
| **Domain** | `common/schema.py`, `llm/types.py`, `retrieval/types.py`, `api/schemas/` | Data models (Pydantic / dataclass) |
| **Infrastructure** | `vector_store/`, `embedding/`, `ingestion/` | External system integrations |
| **Configuration** | `config/settings.py` | Centralized env-based settings |
| **Cross-Cutting** | `common/logger.py`, `api/errors/` | Structured JSON logging, error handling |

### Key Design Decisions

- **Dependency Injection**: Services are wired via `api/deps.py` using FastAPI's `Depends()` with lazy singleton instantiation, enabling easy testing with mock substitutions.
- **Content-Addressable Storage**: Documents are identified by their SHA-256 hash, providing built-in deduplication.
- **Docling-Powered Parsing**: Multi-format document parsing (PDF, DOCX, PPTX, XLSX) with format-specific chunkers and serializers.
- **Separation of Concerns**: `ChromaVectorStore` (query-time search) and `VectorIndexer` (write-time indexing) are separate classes despite both using ChromaDB, keeping read and write paths independent.

### Project Structure

```
qa_agent/
├── src/
│   ├── api/                    # FastAPI application
│   │   ├── main.py             # App factory & lifespan
│   │   ├── deps.py             # Dependency injection (singletons)
│   │   ├── routes/
│   │   │   ├── health.py       # GET  /health/
│   │   │   ├── query.py        # POST /query/chat, /query/retrieve
│   │   │   └── ingest.py       # POST /ingest/, GET/DELETE /ingest/files
│   │   ├── schemas/            # Pydantic request/response models
│   │   └── errors/             # Global exception handlers
│   ├── config/
│   │   └── settings.py         # Pydantic Settings (env-based)
│   ├── llm/
│   │   ├── service.py          # OpenAI chat completion wrapper
│   │   ├── prompts.py          # System & user prompt templates
│   │   └── types.py            # LLMRequest, LLMResponse, LLMContextChunk
│   ├── retrieval/
│   │   ├── retriever.py        # Embed query → vector search → ranked chunks
│   │   └── types.py            # RetrievedChunk, RetrievalResult
│   ├── embedding/
│   │   ├── embedder.py         # OpenAI text-embedding-3 wrapper
│   │   └── indexer.py          # Batch embed + store to ChromaDB
│   ├── vector_store/
│   │   └── chroma_store.py     # ChromaDB PersistentClient wrapper
│   ├── ingestion/
│   │   ├── ingestor.py         # Docling multi-format parser
│   │   ├── page_chunker.py     # PPTX page-level chunker
│   │   └── serializers.py      # Custom table & image serializers
│   ├── common/
│   │   ├── logger.py           # Structured JSON logging
│   │   └── schema.py           # DocumentChunk dataclass
│   ├── scripts/                # CLI utilities
│   │   ├── ingest_books.py     # Batch ingest from data/tech_books/
│   │   ├── embed_chunks.py     # Embed pre-chunked JSON
│   │   ├── ask_question.py     # CLI query tool
│   │   └── test_retrieval.py   # Retrieval smoke test
│   └── streamlit_app.py        # Streamlit UI (Documents + Chat tabs)
├── docker/
│   ├── Dockerfile              # Python 3.10-slim image
│   └── docker-compose.yml      # Independent api & streamlit services
├── tests/                      # Unit & integration tests
├── data/                       # ChromaDB persistence, uploads, raw docs
├── requirements.txt            # Python dependencies
└── .env                        # Environment configuration
```

---

## Development

### Running Tests

```bash
conda activate llm-rag-dev
cd src && python -m pytest ../tests/ -v
```

### Code Quality

```bash
# Type checking
mypy src/

# Linting
ruff check src/

# Formatting
ruff format src/
```

### Development Server

```bash
cd src && uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

---

## Deployment

### Docker

Pre-built Docker configuration is located in `docker/`. The two services (API and Streamlit) are **independent** and can be run separately.

```bash
cd docker

# Run API only
docker compose up api --build

# Run Streamlit only
docker compose up streamlit --build

# Run both
docker compose up --build
```

| Service | Port | URL |
|---------|------|-----|
| **API** | `8000` | `http://localhost:8000/docs` |
| **Streamlit** | `8501` | `http://localhost:8501` |

Both services mount `data/` as a volume for ChromaDB persistence and read configuration from `.env`.

### Production Checklist

- [ ] Set `DEBUG=false` in production
- [ ] Use persistent volume for `data/chroma_db`
- [ ] Configure reverse proxy (nginx/traefik)
- [ ] Set up monitoring (Prometheus/Grafana)
- [ ] Enable HTTPS
- [ ] Implement rate limiting
- [ ] Add authentication

---

## Troubleshooting

### Collection Not Found

```
chromadb.errors.InvalidCollectionException: Collection tech_books does not exist
```

**Solution:** Run ingestion first:
```bash
cd src && python -m scripts.ingest_books
```

### OpenAI API Error

```
openai.AuthenticationError: Incorrect API key provided
```

**Solution:** Verify `.env` file contains valid `OPENAI_API_KEY`.

### Import Errors

**Solution:** Always run from `src/` directory:
```bash
cd src && python -m scripts.ingest_books
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.
