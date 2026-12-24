from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from app.core.config import get_settings
from app.core.security import hash_password, hash_token, new_token, verify_password
from app.db.vector_store import _connect, _lock, default_workspace_id, init_db


def _now() -> datetime:
    return datetime.now(timezone.utc)


def bootstrap_admin() -> None:
    init_db()
    settings = get_settings()
    workspace_id = default_workspace_id()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute("SELECT COUNT(*) FROM users").fetchone()
            if row[0]:
                _adopt_env_password(conn, settings)
                return
            conn.execute(
                """
                INSERT INTO users (id, workspace_id, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, 'admin', ?)
                """,
                (
                    str(uuid.uuid4()),
                    workspace_id,
                    settings.admin_email.strip().lower(),
                    hash_password(settings.admin_password),
                    _now().isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()


def _adopt_env_password(conn, settings) -> None:
    """Replace the factory password once the operator sets ADMIN_PASSWORD."""
    if settings.admin_password == "change-me-now":
        return
    row = conn.execute(
        "SELECT id, password_hash FROM users WHERE email = ? AND role = 'admin'",
        (settings.admin_email.strip().lower(),),
    ).fetchone()
    if not row or not verify_password("change-me-now", row["password_hash"]):
        return
    conn.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (hash_password(settings.admin_password), row["id"]),
    )
    conn.commit()


def authenticate(email: str, password: str) -> dict | None:
    init_db()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, workspace_id, email, password_hash, role FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    finally:
        conn.close()
    if not row or not verify_password(password, row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "workspace_id": row["workspace_id"],
        "email": row["email"],
        "role": row["role"],
    }


def create_session(user_id: str) -> str:
    init_db()
    token = new_token()
    expires = _now() + timedelta(hours=get_settings().session_hours)
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (hash_token(token), user_id, expires.isoformat()),
            )
            conn.commit()
        finally:
            conn.close()
    return token


def user_for_token(token: str) -> dict | None:
    if not token:
        return None
    init_db()
    conn = _connect()
    try:
        row = conn.execute(
            """
            SELECT u.id, u.workspace_id, u.email, u.role, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (hash_token(token),),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    if datetime.fromisoformat(row["expires_at"]) <= _now():
        revoke_session(token)
        return None
    return {
        "id": row["id"],
        "workspace_id": row["workspace_id"],
        "email": row["email"],
        "role": row["role"],
    }


def revoke_session(token: str) -> None:
    if not token:
        return
    with _lock:
        conn = _connect()
        try:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (hash_token(token),))
            conn.commit()
        finally:
            conn.close()


def change_password(user_id: str, current_password: str, new_password: str) -> None:
    if len(new_password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    init_db()
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if not row or not verify_password(current_password, row["password_hash"]):
                raise ValueError("Current password is incorrect.")
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (hash_password(new_password), user_id),
            )
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            conn.commit()
        finally:
            conn.close()


def create_user(workspace_id: str, email: str, password: str, role: str) -> dict:
    if role not in {"admin", "member"}:
        raise ValueError("Role must be admin or member.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    init_db()
    user_id = str(uuid.uuid4())
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO users (id, workspace_id, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    workspace_id,
                    email.strip().lower(),
                    hash_password(password),
                    role,
                    _now().isoformat(),
                ),
            )
            conn.commit()
        except Exception as exc:
            raise ValueError("That email is already in this workspace.") from exc
        finally:
            conn.close()
    return {"id": user_id, "email": email.strip().lower(), "role": role}


def list_users(workspace_id: str) -> list[dict]:
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, email, role, created_at FROM users WHERE workspace_id = ? ORDER BY created_at",
            (workspace_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def add_audit(workspace_id: str, user_id: str, action: str, detail: str) -> None:
    init_db()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO audit_events (id, workspace_id, user_id, action, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), workspace_id, user_id, action, detail[:500], _now().isoformat()),
            )
            conn.commit()
        finally:
            conn.close()


def list_audit(workspace_id: str, limit: int = 50) -> list[dict]:
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT a.action, a.detail, a.created_at, u.email
            FROM audit_events a
            LEFT JOIN users u ON u.id = a.user_id
            WHERE a.workspace_id = ?
            ORDER BY a.created_at DESC
            LIMIT ?
            """,
            (workspace_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def api_key_user() -> dict | None:
    """Machine access for the default workspace when API_KEY is configured."""
    settings = get_settings()
    if not settings.api_key:
        return None
    init_db()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, workspace_id, email, role FROM users WHERE workspace_id = ? AND role = 'admin' ORDER BY created_at LIMIT 1",
            (default_workspace_id(),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
