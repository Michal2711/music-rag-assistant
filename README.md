---
title: Music RAG Assistant
emoji: 🎵
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Music RAG Assistant

An AI-powered research assistant for querying and analysing academic documents about music AI generation. Built with a **Retrieval-Augmented Generation (RAG)** architecture using a LangGraph ReAct agent, FastAPI, ChromaDB, and OpenAI — fully containerised with Docker.

***

## Live Demo

The application is deployed at:
**https://huggingface.co/spaces/Michal2711/music-rag-assistant**

***

## Features

- **Semantic document search** — MMR retrieval across PDF research papers in Polish and English
- **ReAct agent** (LangGraph) — selects the appropriate tool based on question type
- **Multi-document support** — query across all documents or filter by a specific paper
- **Streaming responses** — real-time token-by-token output via Server-Sent Events
- **Dual embedding strategies** — OpenAI `text-embedding-3-small` or local `all-MiniLM-L6-v2` via SentenceTransformers
- **Two-level evaluation pipeline** — retrieval metrics (keyword precision, source hit rate) and LLM-as-judge answer scoring
- **Unit and integration tests** — pytest with mocks for tool logic and agent behaviour
- **Fully containerised** — single `docker compose up --build` to run the entire stack

***

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                Frontend (HTML / JS)                  │
│       Streaming chat UI · Document selector          │
└───────────────────────┬─────────────────────────────┘
                        │ HTTP / SSE
┌───────────────────────▼─────────────────────────────┐
│               FastAPI  (port 7860)                   │
│  /query/stream · /query · /ingest · /documents       │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│          LangGraph ReAct Agent  (gpt-4o-mini)        │
│                                                      │
│  Tools:                                              │
│  · search_documents      — MMR retrieval + filter    │
│  · list_documents        — list available PDFs       │
│  · summarize_document    — summarise a single paper  │
│  · compare_across_docs   — cross-document analysis   │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│      ChromaDB  (persistent volume: chroma_data)      │
│      Embeddings : OpenAI text-embedding-3-small      │
│      Chunking   : 500 chars · 50 overlap · MMR k=8   │
└─────────────────────────────────────────────────────┘
```

***

## Quick Start

### Clone the repository

```bash
git clone https://huggingface.co/spaces/Michal2711/music-rag-assistant
cd music-rag-assistant
```

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- OpenAI API key — [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

### 1. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set your API key:

```env
OPENAI_API_KEY=sk-proj-...
```

> **Hugging Face Spaces:** Add `OPENAI_API_KEY` in **Settings → Variables and secrets**
> instead of using a `.env` file. Never commit the key to the repository.

### 2. Add PDF documents

Place PDF files in `data/documents/`:

```
data/
└── documents/
    ├── SONICS.pdf
    └── Symbotunes.pdf
```

### 3. Build and run

```bash
docker compose up --build
```

The application will build the image, chunk and embed all PDF documents, persist them to ChromaDB, and start the API server at **http://localhost:7860**.

Expected startup output:

```
app-1  | Loaded 34 pages from PDFs
app-1  | Split into 265 chunks
app-1  | Generating embeddings and saving to ChromaDB...
app-1  | Completed! Documents in database: 265
app-1  | Ready!
```

***

## API Reference

### `POST /query/stream` *(recommended)*

Streams the response token by token using Server-Sent Events.

**Request body:**

```json
{
  "question": "What generative models does Symbotunes implement?",
  "selected_document": "Symbotunes.pdf"
}
```

`selected_document` is optional — omit it to query across all ingested documents.

**Response:** `text/event-stream`

```
data: "The Symbotunes project implements three generative models"
data: ": Folk-RNN, MusicVAE, and a GPT-2 model fine-tuned on ABC notation..."
data: [DONE]
```

***

### `POST /query`

Synchronous endpoint returning a complete answer.

**Request body:**

```json
{
  "question": "What is the SONICS dataset?"
}
```

**Response:**

```json
{
  "answer": "The SONICS dataset is a benchmark for detecting AI-generated music...",
  "processing_time_seconds": 3.42
}
```

***

### `GET /health`

Returns the current API and agent status.

```json
{ "status": "ok", "agent_loaded": true }
```

***

### `GET /documents`

Lists all ingested documents and chunk counts.

```json
{
  "total_chunks": 265,
  "total_documents": 2,
  "sources": ["SONICS.pdf", "Symbotunes.pdf"]
}
```

***

### `GET /documents/stats`

Returns per-document chunk distribution.

```json
{
  "chunks_per_document": {
    "SONICS.pdf": 243,
    "Symbotunes.pdf": 22
  }
}
```

***

### `POST /ingest`

Triggers manual re-ingestion of documents from a given directory.

**Request body:**

```json
{ "data_dir": "data/documents" }
```

***

## Project Structure

```
music-rag-assistant/
├── app/
│   ├── agent.py          # LangGraph ReAct agent and tool registration
│   ├── config.py         # Pydantic settings — loaded from .env
│   ├── ingest.py         # PDF loading, chunking, and ChromaDB ingestion
│   ├── main.py           # FastAPI application, lifespan handler, all endpoints
│   ├── retriever.py      # ChromaDB vector store and embedding strategies
│   └── tools.py          # LangChain tools: list, summarize, compare
├── data/
│   └── documents/        # Place PDF files here before starting the container
├── evaluation/
│   ├── eval_dataset.py   # 6-question evaluation dataset with expected keywords
│   ├── keywords.py       # Whole-word keyword matching shared by both levels
│   ├── eval_retrieval.py # Level 1: retrieval metrics — no LLM calls
│   └── eval_answers.py   # Level 2: answer quality — LLM-as-judge scoring
├── frontend/
│   └── index.html        # Single-page chat interface served by FastAPI
├── tests/
│   ├── test_evaluation.py         # Dataset and keyword matching checks
│   ├── test_tools.py              # Unit tests for tools with mocked dependencies
│   └── test_agent_integration.py  # End-to-end integration tests for the agent
├── .env.example          # Environment variable template
├── conftest.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

***

## Configuration

All settings are loaded from `.env` via Pydantic Settings:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `EMBEDDING_MODEL` | `openai` | `openai` or `huggingface` |
| `COLLECTION_NAME` | `music_rag` | ChromaDB collection name |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Character overlap between consecutive chunks |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Path for ChromaDB persistence |

### Using local embeddings

To run without OpenAI embedding costs, set:

```env
EMBEDDING_MODEL=huggingface
```

This uses `all-MiniLM-L6-v2` via SentenceTransformers, running entirely offline after the initial model download.

***

## Running Tests

**Unit tests** — no API key required, all dependencies mocked:

```bash
docker compose run --rm app pytest -m "not integration" -v
```

**Integration tests** — requires a valid `OPENAI_API_KEY` in `.env`:

```bash
docker compose run --rm app pytest tests/test_agent_integration.py -v -m integration
```

***

## Evaluation

The `evaluation/` module provides a two-level pipeline for measuring system quality.

### Level 1 — Retrieval quality

Measures **keyword precision** (how many expected keywords appear in retrieved chunks) and **source hit rate** (whether the correct document was retrieved). No LLM calls — runs in seconds.

```bash
cd evaluation && python eval_retrieval.py
```

Results are saved to `evaluation/retrieval_results.json`.

### Level 2 — Answer quality

Measures **keyword coverage** in the final answer and an **LLM-as-judge score** (1–5) using GPT to evaluate answer completeness and grounding in the source documents.

```bash
cd evaluation && python eval_answers.py
```

Results are saved to `evaluation/answer_results.json`.

***

## Frontend

The application includes a single-page chat interface served directly by FastAPI at `http://localhost:7860`. Key capabilities:

- **Streaming chat** — responses are rendered token by token as they arrive
- **Document selector** — filter queries to a single ingested PDF
- **Stats bar** — live display of question count, average response time, and total documents in the database
- **Dark / light mode** — respects system preference with a manual toggle
- **Stop button** — abort an in-progress streaming response at any time

***

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` / `all-MiniLM-L6-v2` |
| Agent framework | LangGraph (ReAct) |
| RAG / retrieval | LangChain + ChromaDB (MMR, k=8) |
| API server | FastAPI + Gunicorn + Uvicorn |
| Containerisation | Docker + Docker Compose |
| PDF loading | LangChain `PyPDFLoader` |
| Testing | pytest (unit + integration) |
| Settings | Pydantic Settings |

***

## Implementation Notes

- On first startup, embedding generation takes approximately 30–60 seconds depending on document size and the chosen embedding model.
- Two Gunicorn workers use a file lock (`/tmp/ingest.lock`) at startup to prevent concurrent duplicate ingestion — only the first worker to acquire the lock performs the ingest; the second skips it.
- Adding new documents requires clearing the existing volume and restarting: `docker compose down --volumes && docker compose up`.

***

## License

MIT