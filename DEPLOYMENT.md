# Deploy

## Render

Web service, Python, root `AI-Knowledge-Assistant`:

| Field | Value |
|---|---|
| Build | `pip install -r requirements.txt` |
| Start | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health | `/health` |
| Instance | Standard (embeddings need RAM) |

Required before a customer uses it: `ADMIN_EMAIL`, `ADMIN_PASSWORD`, `SECRET_KEY`.
If the admin account still uses `change-me-now`, a restart adopts the new `ADMIN_PASSWORD`. After the customer changes the password in the UI, update it there.

Optional env: `OPENAI_API_KEY`, `API_KEY`, `EMBEDDING_MODEL`, `CORS_ORIGINS`.

Disk is ephemeral on free Render: uploaded files and the SQLite index reset on deploy. Attach a disk at `/app/data` if you need persistence.

## Docker Compose

```bash
docker compose up --build
```
