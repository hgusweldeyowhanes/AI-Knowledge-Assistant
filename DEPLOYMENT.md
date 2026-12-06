# Deploy

## Render

Web service, Python, root `AI-Knowledge-Assistant`:

| Field | Value |
|---|---|
| Build | `pip install -r requirements.txt` |
| Start | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health | `/health` |
| Instance | Standard (embeddings need RAM) |

Optional env: `OPENAI_API_KEY`, `API_KEY`, `EMBEDDING_MODEL`.

Disk is ephemeral on free Render: uploaded files and the SQLite index reset on deploy. Attach a disk at `/app/data` if you need persistence.

## Docker Compose

```bash
docker compose up --build
```
