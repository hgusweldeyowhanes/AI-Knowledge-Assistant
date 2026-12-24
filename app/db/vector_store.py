from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone

import numpy as np

from app.core.config import get_settings

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    settings = get_settings()
    settings.ensure_dirs()
    conn = sqlite3.connect(settings.store_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def init_db() -> None:
    with _lock:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            if "workspace_id" not in _columns(conn, "documents"):
                conn.execute("ALTER TABLE documents ADD COLUMN workspace_id TEXT")
            if "workspace_id" not in _columns(conn, "chunks"):
                conn.execute("ALTER TABLE chunks ADD COLUMN workspace_id TEXT")
            if "workspace_id" not in _columns(conn, "messages"):
                conn.execute("ALTER TABLE messages ADD COLUMN workspace_id TEXT")
            workspace = conn.execute("SELECT id FROM workspaces ORDER BY created_at LIMIT 1").fetchone()
            if not workspace:
                workspace_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO workspaces (id, name, created_at) VALUES (?, ?, ?)",
                    (workspace_id, "Default workspace", datetime.now(timezone.utc).isoformat()),
                )
            else:
                workspace_id = workspace["id"]
            conn.execute(
                "UPDATE documents SET workspace_id = ? WHERE workspace_id IS NULL OR workspace_id = ''",
                (workspace_id,),
            )
            conn.execute(
                "UPDATE chunks SET workspace_id = ? WHERE workspace_id IS NULL OR workspace_id = ''",
                (workspace_id,),
            )
            conn.execute(
                "UPDATE messages SET workspace_id = ? WHERE workspace_id IS NULL OR workspace_id = ''",
                (workspace_id,),
            )
            conn.commit()
        finally:
            conn.close()


def default_workspace_id() -> str:
    init_db()
    conn = _connect()
    try:
        row = conn.execute("SELECT id FROM workspaces ORDER BY created_at LIMIT 1").fetchone()
        return row["id"]
    finally:
        conn.close()


def add_document(filename: str, doc_type: str, chunks: list[dict], workspace_id: str | None = None) -> str:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    doc_id = str(uuid.uuid4())
    created = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "INSERT INTO documents (id, filename, doc_type, created_at, workspace_id) VALUES (?, ?, ?, ?, ?)",
                (doc_id, filename, doc_type, created, workspace_id),
            )
            for chunk in chunks:
                conn.execute(
                    """
                    INSERT INTO chunks (id, document_id, filename, page, text, embedding, workspace_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk["id"],
                        doc_id,
                        filename,
                        chunk.get("page"),
                        chunk["text"],
                        np.asarray(chunk["embedding"], dtype=np.float32).tobytes(),
                        workspace_id,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
    return doc_id


def list_documents(workspace_id: str | None = None) -> list[dict]:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.doc_type, d.created_at, COUNT(c.id) AS chunks
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            WHERE d.workspace_id = ?
            GROUP BY d.id
            ORDER BY d.created_at DESC
            """,
            (workspace_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_document(doc_id: str, workspace_id: str | None = None) -> bool:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM documents WHERE id = ? AND workspace_id = ?",
                (doc_id, workspace_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def stats(workspace_id: str | None = None) -> dict:
    init_db()
    conn = _connect()
    try:
        if workspace_id:
            docs = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()[0]
            chunks = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()[0]
        else:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": docs, "chunks": chunks}
    finally:
        conn.close()


def fetch_chunks(
    source: str | None = None,
    document_ids: list[str] | None = None,
    sources: list[str] | None = None,
    workspace_id: str | None = None,
) -> list[dict]:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    conn = _connect()
    try:
        clauses: list[str] = ["workspace_id = ?"]
        params: list[str] = [workspace_id]
        ids = [d for d in (document_ids or []) if d]
        names = [s for s in (sources or []) if s]
        if source:
            names.append(source)
        # de-dupe names while preserving order
        seen_names: set[str] = set()
        unique_names: list[str] = []
        for name in names:
            if name not in seen_names:
                seen_names.add(name)
                unique_names.append(name)

        if ids:
            placeholders = ",".join("?" for _ in ids)
            clauses.append(f"document_id IN ({placeholders})")
            params.extend(ids)
        if unique_names:
            placeholders = ",".join("?" for _ in unique_names)
            clauses.append(f"filename IN ({placeholders})")
            params.extend(unique_names)

        # Workspace is required. Document id and filename filters stay optional.
        filters = clauses[1:]
        where = "workspace_id = ?"
        if filters:
            where += " AND (" + " OR ".join(f"({c})" for c in filters) + ")"
        rows = conn.execute(f"SELECT * FROM chunks WHERE {where}", params).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["embedding"] = np.frombuffer(item["embedding"], dtype=np.float32)
            out.append(item)
        return out
    finally:
        conn.close()


def get_chunk(chunk_id: str, workspace_id: str | None = None) -> dict | None:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, document_id, filename, page, text FROM chunks WHERE id = ? AND workspace_id = ?",
            (chunk_id, workspace_id),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def add_message(session_id: str, role: str, content: str, workspace_id: str | None = None) -> None:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "INSERT INTO messages (id, session_id, role, content, created_at, workspace_id) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(uuid.uuid4()),
                    session_id,
                    role,
                    content,
                    datetime.now(timezone.utc).isoformat(),
                    workspace_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def session_history(session_id: str, limit: int = 8, workspace_id: str | None = None) -> list[dict]:
    init_db()
    workspace_id = workspace_id or default_workspace_id()
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT role, content FROM messages
            WHERE session_id = ? AND workspace_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (session_id, workspace_id, limit),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]
    finally:
        conn.close()
