from __future__ import annotations

import uuid
from pathlib import Path

from app.core.config import get_settings
from app.db import vector_store
from app.services.embeddings import embed_texts
from app.utils.chunking import recursive_split
from app.utils.file_handlers import extract_pages


def ingest_file(path: Path, filename: str | None = None, workspace_id: str | None = None) -> dict:
    settings = get_settings()
    name = filename or path.name
    pages = extract_pages(path)
    records = []
    for page, text in pages:
        for chunk in recursive_split(text, settings.chunk_size, settings.chunk_overlap):
            records.append({"page": page, "text": chunk})
    if not records:
        raise ValueError("No text chunks produced.")
    vectors = embed_texts([item["text"] for item in records])
    chunks = []
    for item, vector in zip(records, vectors):
        chunks.append(
            {
                "id": str(uuid.uuid4()),
                "page": item["page"],
                "text": item["text"],
                "embedding": vector,
            }
        )
    workspace_id = workspace_id or vector_store.default_workspace_id()
    doc_id = vector_store.add_document(name, path.suffix.lower().lstrip("."), chunks, workspace_id)
    folder = settings.documents_dir / workspace_id
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{doc_id}_{name}"
    if path.resolve() != dest.resolve():
        dest.write_bytes(path.read_bytes())
    return {"id": doc_id, "filename": name, "chunks": len(chunks)}
