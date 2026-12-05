import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.api.routes import router
from app.core.config import ROOT, get_settings
from app.core.logging import setup_logging
from app.db import vector_store
from app.services.ingestion import ingest_file

setup_logging()
settings = get_settings()
app = FastAPI(title=settings.app_name, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


def seed_sample() -> None:
    counts = vector_store.stats()
    if counts["documents"]:
        return
    sample = ROOT / "data" / "sample" / "employee_handbook.md"
    if sample.exists():
        ingest_file(sample, sample.name)


@app.on_event("startup")
def on_startup():
    vector_store.init_db()
    if os.environ.get("RAG_SKIP_SEED") == "1":
        return
    try:
        seed_sample()
    except Exception:
        pass


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
