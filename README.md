# AI Knowledge Assistant

**Repository name: `AI-Knowledge-Assistant`**

Retrieval-Augmented Generation (RAG) over private documents. Upload PDF, DOCX, TXT, or Markdown, ask a question, and get an answer with source citations.

Works offline by default (local MiniLM embeddings + grounded extractive answers). Set `OPENAI_API_KEY` or Ollama to use a full LLM.

## Features

- Upload PDF / DOCX / TXT / MD
- Recursive chunking (size 1000, overlap 150)
- Local embeddings (`all-MiniLM-L6-v2`)
- Persistent SQLite vector store
- Hybrid search (vector cosine + BM25) and overlap re-ranking
- Citations (document + page) with full-chunk preview
- Multi-document select / compare (`document_ids` on query)
- Suggested follow-up questions after each answer
- Export Q&A + citations as Markdown (Print / Save as PDF in the UI)
- Conversation sessions
- FastAPI + web UI (Streamlit optional)
- Streaming (`POST /query/stream`)
- Optional API key
- Heuristic evaluation set (20 handbook questions)
- Docker Compose

## Quick start

```bash
cd AI-Knowledge-Assistant
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # optional
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

The sample **Northwind Labs employee handbook** is indexed on first start.

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How many remote days are allowed per week?\"}"
```

Streamlit UI (API must already be running):

```bash
streamlit run frontend/streamlit_app.py
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Demo UI |
| GET | `/health` | Store + model status |
| POST | `/upload` | Multipart `files` |
| GET | `/documents` | Indexed files |
| DELETE | `/documents/{id}` | Remove a file and its chunks |
| GET | `/chunks/{id}` | Full chunk text for citation preview |
| POST | `/query` | `{ "question", "top_k", "session_id", "document_ids", "filter" }` → includes `follow_ups` |
| POST | `/query/stream` | SSE tokens |
| POST | `/export` | Markdown download of Q&A + sources (or `session_id`) |

## Evaluation

```bash
python -m app.eval.run_eval
```

Metrics from the bundled handbook set (20 questions, extractive generator, no paid LLM):

Faithfulness: **0.87** · Answer relevancy: **0.61** · Context precision: **1.00** · Expected-answer overlap: **0.85**

## Docker

```bash
docker compose up --build
```

## Stack

Python, FastAPI, sentence-transformers, pypdf, python-docx, NumPy/SQLite vector store, optional OpenAI or Ollama.

This is a portfolio RAG demo, not a multi-tenant compliance product. Add `OPENAI_API_KEY` for stronger generation; keep documents off public hosts if they are confidential.
