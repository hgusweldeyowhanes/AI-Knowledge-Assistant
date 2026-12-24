from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=20)
    session_id: Optional[str] = None
    filter: Optional[dict[str, Any]] = None
    document_ids: Optional[list[str]] = None


class Source(BaseModel):
    document: str
    document_id: Optional[str] = None
    page: Optional[int] = None
    chunk_id: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    model: str
    session_id: Optional[str] = None
    follow_ups: list[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    id: str
    filename: str
    doc_type: str
    chunks: int
    created_at: str


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    embedding_model: str
    llm: str


class ChunkDetail(BaseModel):
    id: str
    document_id: str
    filename: str
    page: Optional[int] = None
    text: str


class ExportSource(BaseModel):
    document: str
    page: Optional[int] = None
    snippet: str = ""
    chunk_id: Optional[str] = None
    score: Optional[float] = None


class ExportRequest(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None
    sources: Optional[list[ExportSource]] = None
    session_id: Optional[str] = None


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=8, max_length=200)


class UserCreate(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=8, max_length=200)
    role: str = "member"


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=8, max_length=200)
    new_password: str = Field(min_length=8, max_length=200)
