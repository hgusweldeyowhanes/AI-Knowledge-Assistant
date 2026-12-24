# AI Knowledge Assistant

**Repository name: `AI-Knowledge-Assistant`**

Retrieval-Augmented Generation (RAG) over private documents. Sign in, upload PDF, DOCX, TXT, or Markdown, ask a question, and get an answer with source citations.

Works offline by default (local MiniLM embeddings + grounded extractive answers). Set `OPENAI_API_KEY` or Ollama to use a full LLM.

## Features

- Sign-in, admin and member roles, and password change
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

Sign in with the admin account from `.env`. Until you change it, the local default is `admin@example.com` / `change-me-now`.

The sample **Northwind Labs employee handbook** is indexed on first start.

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"email\":\"admin@example.com\",\"password\":\"change-me-now\"}" \
  | python -c "import sys,json; print(json.load(sys.stdin)['token'])")

curl -s -X POST http://127.0.0.1:8000/query \
  -H "Authorization: Bearer $TOKEN" \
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
| POST | `/auth/login` | `{ "email", "password" }` → session token |
| GET | `/auth/me` | Current user |
| POST | `/auth/password` | Signed-in user changes password |
| POST | `/auth/users` | Admin creates a workspace user |
| GET | `/audit` | Admin audit log |
| POST | `/upload` | Admin multipart `files` |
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

## Sell a pilot

This install is ready for a paid pilot with one organization.

1. Copy `.env.example` to `.env`.
2. Set `ADMIN_EMAIL`, `ADMIN_PASSWORD`, and `SECRET_KEY` to values the customer will own.
3. Start the app and sign in.
4. Change the admin password in the UI, or set `ADMIN_PASSWORD` before the first customer login if the account still uses the factory password.
5. An admin uploads the customer’s documents and adds member accounts. Members can ask questions and export cited answers.
6. Documents, chunks, and chat history stay inside the signed-in workspace.

Default login before you change it: `admin@example.com` / `change-me-now`.

What a pilot includes: login, admin and member roles, password change, one private workspace per install, cited answers, refusal when the files do not support an answer, upload limits, document delete, and an admin audit log.

What it does not include yet: billing, SSO, encryption at rest, or a compliance certification. Do not sell it as a bank or hospital system until those controls exist.

Add `OPENAI_API_KEY` for stronger generation. Keep confidential documents on a host the customer controls.
