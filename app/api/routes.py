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
    LoginRequest,
    PasswordChange,
    QueryRequest,
    QueryResponse,
    Source,
    UserCreate,
)
from app.core.config import get_settings
from app.db import accounts, vector_store
from app.services.generation import (
    build_export_markdown,
    generate_answer,
    iter_answer_tokens,
    suggest_follow_ups,
)
from app.services.ingestion import ingest_file
from app.services.retrieval import retrieve
from app.utils.file_handlers import ALLOWED_SUFFIXES, safe_filename

router = APIRouter()


def _bearer(authorization: str | None) -> str:
    if not authorization:
        return ""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()


def current_user(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict:
    user = accounts.user_for_token(_bearer(authorization))
    if user:
        return user
    expected = get_settings().api_key
    if expected and x_api_key == expected:
        machine = accounts.api_key_user()
        if machine:
            return machine
    raise HTTPException(status_code=401, detail="Sign in required.")


def require_admin(user: dict = Depends(current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user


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


def _grounded(chunks: list[dict]) -> list[dict]:
    if not chunks:
        return []
    best_vector = max(float(chunk.get("vector_score") or 0.0) for chunk in chunks)
    if best_vector < get_settings().min_vector_score:
        return []
    kept = [chunk for chunk in chunks if float(chunk.get("score") or 0.0) >= 0.15]
    if not kept:
        return []
    best = max(float(chunk.get("score") or 0.0) for chunk in kept)
    floor = max(0.15, 0.6 * best)
    return [chunk for chunk in kept if float(chunk.get("score") or 0.0) >= floor]


@router.get("/health", response_model=HealthResponse)
def health():
    settings = get_settings()
    llm = "extractive-grounded"
    if settings.openai_api_key:
        llm = settings.llm_model
    elif settings.ollama_base_url:
        llm = settings.ollama_model
    return HealthResponse(
        status="ok",
        documents=0,
        chunks=0,
        embedding_model=settings.embedding_model,
        llm=llm,
    )


@router.post("/auth/login")
def login(body: LoginRequest):
    user = accounts.authenticate(body.email, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = accounts.create_session(user["id"])
    accounts.add_audit(user["workspace_id"], user["id"], "login", user["email"])
    return {"token": token, "user": {"email": user["email"], "role": user["role"]}}


@router.post("/auth/logout")
def logout(authorization: str | None = Header(default=None), user: dict = Depends(current_user)):
    accounts.revoke_session(_bearer(authorization))
    accounts.add_audit(user["workspace_id"], user["id"], "logout", user["email"])
    return {"ok": True}


@router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return {"email": user["email"], "role": user["role"]}


@router.post("/auth/password")
def change_password(body: PasswordChange, user: dict = Depends(current_user)):
    try:
        accounts.change_password(user["id"], body.current_password, body.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = accounts.create_session(user["id"])
    accounts.add_audit(user["workspace_id"], user["id"], "password.change", user["email"])
    return {"ok": True, "token": token}


@router.get("/auth/users")
def users(user: dict = Depends(require_admin)):
    return accounts.list_users(user["workspace_id"])


@router.post("/auth/users")
def add_user(body: UserCreate, user: dict = Depends(require_admin)):
    try:
        created = accounts.create_user(user["workspace_id"], body.email, body.password, body.role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    accounts.add_audit(user["workspace_id"], user["id"], "user.create", created["email"])
    return created


@router.get("/audit")
def audit(user: dict = Depends(require_admin)):
    return accounts.list_audit(user["workspace_id"])


@router.get("/documents", response_model=list[DocumentInfo])
def documents(user: dict = Depends(current_user)):
    rows = vector_store.list_documents(user["workspace_id"])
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
def delete_document(doc_id: str, user: dict = Depends(require_admin)):
    if not vector_store.delete_document(doc_id, user["workspace_id"]):
        raise HTTPException(status_code=404, detail="Document not found.")
    accounts.add_audit(user["workspace_id"], user["id"], "document.delete", doc_id)
    return {"ok": True, "id": doc_id}


@router.get("/chunks/{chunk_id}", response_model=ChunkDetail)
def chunk_detail(chunk_id: str, user: dict = Depends(current_user)):
    row = vector_store.get_chunk(chunk_id, user["workspace_id"])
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
async def upload(files: list[UploadFile] = File(...), user: dict = Depends(require_admin)):
    settings = get_settings()
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    saved = []
    for upload in files:
        try:
            filename = safe_filename(upload.filename or "")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"Unsupported type: {suffix}")
        payload = await upload.read()
        if len(payload) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large.")
        folder = settings.documents_dir / user["workspace_id"]
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"upload_{uuid.uuid4().hex}_{filename}"
        dest.write_bytes(payload)
        try:
            saved.append(ingest_file(dest, filename, user["workspace_id"]))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    accounts.add_audit(
        user["workspace_id"],
        user["id"],
        "document.upload",
        ", ".join(item["filename"] for item in saved),
    )
    return {"ok": True, "documents": saved}


def _answer(body: QueryRequest, user: dict) -> tuple[str, str, list[dict], str, bool]:
    source, document_ids, sources = _resolve_retrieve_args(body)
    chunks = _grounded(
        retrieve(
            body.question,
            top_k=body.top_k,
            source=source,
            document_ids=document_ids,
            sources=sources,
            workspace_id=user["workspace_id"],
        )
    )
    session_id = body.session_id or str(uuid.uuid4())
    compare = bool(document_ids and len(document_ids) >= 2) or bool(sources and len(sources) >= 2)
    answer, model = generate_answer(
        body.question,
        chunks,
        session_id=session_id,
        compare=compare,
        workspace_id=user["workspace_id"],
    )
    vector_store.add_message(session_id, "user", body.question, user["workspace_id"])
    vector_store.add_message(session_id, "assistant", answer, user["workspace_id"])
    accounts.add_audit(user["workspace_id"], user["id"], "query", body.question)
    return answer, model, chunks, session_id, compare


@router.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, user: dict = Depends(current_user)):
    answer, model, chunks, session_id, _compare = _answer(body, user)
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
def query_stream(body: QueryRequest, user: dict = Depends(current_user)):
    answer, _model, _chunks, _session_id, _compare = _answer(body, user)

    def event_stream():
        for token in iter_answer_tokens(answer):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/export")
def export_qa(body: ExportRequest, user: dict = Depends(current_user)):
    question = (body.question or "").strip()
    answer = (body.answer or "").strip()
    sources = [s.model_dump() for s in (body.sources or [])]
    session_messages = None

    if body.session_id and (not question or not answer):
        session_messages = vector_store.session_history(
            body.session_id, limit=40, workspace_id=user["workspace_id"]
        )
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
