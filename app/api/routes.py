from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse

from app.api.schemas import (
    ChunkDetail,
    DocumentInfo,
    ExportRequest,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    Source,
)
from app.core.config import get_settings
from app.db import vector_store
from app.services.generation import (
    build_export_markdown,
    generate_answer,
    iter_answer_tokens,
    suggest_follow_ups,
)
from app.services.ingestion import ingest_file
from app.services.retrieval import retrieve
from app.utils.file_handlers import ALLOWED_SUFFIXES

router = APIRouter()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _resolve_retrieve_args(body: QueryRequest) -> tuple[str | None, list[str] | None, list[str] | None]:
    source = None
    sources: list[str] | None = None
    if body.filter:
        source = body.filter.get("source") or body.filter.get("document")
        raw = body.filter.get("sources") or body.filter.get("documents")
        if isinstance(raw, list):
            sources = [str(item) for item in raw if item]
        elif isinstance(raw, str) and raw:
            sources = [raw]
    document_ids = [d for d in (body.document_ids or []) if d] or None
    return source, document_ids, sources


@router.get("/health", response_model=HealthResponse)
def health():
    settings = get_settings()
    counts = vector_store.stats()
    llm = "extractive-grounded"
    if settings.openai_api_key:
        llm = settings.llm_model
    elif settings.ollama_base_url:
        llm = settings.ollama_model
    return HealthResponse(
        status="ok",
        documents=counts["documents"],
        chunks=counts["chunks"],
        embedding_model=settings.embedding_model,
        llm=llm,
    )


@router.get("/documents", response_model=list[DocumentInfo])
def documents(_: None = Depends(require_api_key)):
    rows = vector_store.list_documents()
    return [
        DocumentInfo(
            id=row["id"],
            filename=row["filename"],
            doc_type=row["doc_type"],
            chunks=row["chunks"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, _: None = Depends(require_api_key)):
    if not vector_store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"ok": True, "id": doc_id}


@router.get("/chunks/{chunk_id}", response_model=ChunkDetail)
def chunk_detail(chunk_id: str, _: None = Depends(require_api_key)):
    row = vector_store.get_chunk(chunk_id)
    if not row:
        raise HTTPException(status_code=404, detail="Chunk not found.")
    return ChunkDetail(
        id=row["id"],
        document_id=row["document_id"],
        filename=row["filename"],
        page=row.get("page"),
        text=row["text"],
    )


@router.post("/upload")
async def upload(files: list[UploadFile] = File(...), _: None = Depends(require_api_key)):
    settings = get_settings()
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    saved = []
    for upload in files:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"Unsupported type: {suffix}")
        payload = await upload.read()
        if len(payload) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large.")
        dest = settings.documents_dir / (upload.filename or f"upload{suffix}")
        dest.write_bytes(payload)
        try:
            saved.append(ingest_file(dest, dest.name))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "documents": saved}


@router.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, _: None = Depends(require_api_key)):
    source, document_ids, sources = _resolve_retrieve_args(body)
    chunks = retrieve(
        body.question,
        top_k=body.top_k,
        source=source,
        document_ids=document_ids,
        sources=sources,
    )
    session_id = body.session_id or str(uuid.uuid4())
    compare = bool(document_ids and len(document_ids) >= 2) or bool(sources and len(sources) >= 2)
    answer, model = generate_answer(body.question, chunks, session_id=session_id, compare=compare)
    vector_store.add_message(session_id, "user", body.question)
    vector_store.add_message(session_id, "assistant", answer)
    source_models = [
        Source(
            document=chunk["document"],
            document_id=chunk.get("document_id"),
            page=chunk.get("page"),
            chunk_id=chunk["chunk_id"],
            score=round(chunk["score"], 4),
            snippet=chunk["text"][:280],
        )
        for chunk in chunks
    ]
    follow_ups = suggest_follow_ups(body.question, chunks)
    return QueryResponse(
        answer=answer,
        sources=source_models,
        model=model,
        session_id=session_id,
        follow_ups=follow_ups,
    )


@router.post("/query/stream")
def query_stream(body: QueryRequest, _: None = Depends(require_api_key)):
    source, document_ids, sources = _resolve_retrieve_args(body)
    chunks = retrieve(
        body.question,
        top_k=body.top_k,
        source=source,
        document_ids=document_ids,
        sources=sources,
    )
    compare = bool(document_ids and len(document_ids) >= 2) or bool(sources and len(sources) >= 2)
    answer, _model = generate_answer(
        body.question, chunks, session_id=body.session_id, compare=compare
    )

    def event_stream():
        for token in iter_answer_tokens(answer):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/export")
def export_qa(body: ExportRequest, _: None = Depends(require_api_key)):
    question = (body.question or "").strip()
    answer = (body.answer or "").strip()
    sources = [s.model_dump() for s in (body.sources or [])]
    session_messages = None

    if body.session_id and (not question or not answer):
        session_messages = vector_store.session_history(body.session_id, limit=40)
        if not session_messages and not question and not answer:
            raise HTTPException(status_code=404, detail="No session messages to export.")
        if not question:
            for msg in reversed(session_messages):
                if msg.get("role") == "user":
                    question = msg.get("content") or ""
                    break
        if not answer:
            for msg in reversed(session_messages):
                if msg.get("role") == "assistant":
                    answer = msg.get("content") or ""
                    break

    if not question and not answer and not session_messages:
        raise HTTPException(status_code=400, detail="Provide question/answer or session_id.")

    markdown = build_export_markdown(
        question=question or "(no question)",
        answer=answer or "(no answer)",
        sources=sources or None,
        session_messages=session_messages,
    )
    filename = f"rag-export-{uuid.uuid4().hex[:8]}.md"
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
