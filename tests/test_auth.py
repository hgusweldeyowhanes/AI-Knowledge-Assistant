from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db import accounts, vector_store
from app.main import app


def _client(tmp_path, monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "store.sqlite3"))
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path / "docs"))
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.com")
    monkeypatch.setenv("ADMIN_PASSWORD", "change-me-now")
    monkeypatch.setenv("RAG_SKIP_SEED", "1")
    get_settings.cache_clear()
    settings = get_settings()
    settings.store_path = tmp_path / "store.sqlite3"
    settings.documents_dir = tmp_path / "docs"
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    vector_store.init_db()
    accounts.bootstrap_admin()
    return TestClient(app)


def test_documents_require_login(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/documents").status_code == 401


def test_login_and_workspace_documents(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    denied = client.post("/auth/login", json={"email": "admin@example.com", "password": "wrong-password"})
    assert denied.status_code == 401
    login = client.post("/auth/login", json={"email": "admin@example.com", "password": "change-me-now"})
    assert login.status_code == 200
    token = login.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    docs = client.get("/documents", headers=headers)
    assert docs.status_code == 200
    assert docs.json() == []
    created = client.post(
        "/auth/users",
        headers=headers,
        json={"email": "member@example.com", "password": "member-pass", "role": "member"},
    )
    assert created.status_code == 200
    member = client.post("/auth/login", json={"email": "member@example.com", "password": "member-pass"})
    member_headers = {"Authorization": f"Bearer {member.json()['token']}"}
    blocked = client.post("/upload", headers=member_headers, files={"files": ("note.md", b"hello", "text/markdown")})
    assert blocked.status_code == 403
    audit = client.get("/audit", headers=headers)
    assert audit.status_code == 200
    assert any(row["action"] == "login" for row in audit.json())
    blocked_query = client.post("/query", json={"question": "How many remote days?"})
    assert blocked_query.status_code == 401
    changed = client.post(
        "/auth/password",
        headers=headers,
        json={"current_password": "change-me-now", "new_password": "new-admin-pass"},
    )
    assert changed.status_code == 200
    stale = client.get("/documents", headers=headers)
    assert stale.status_code == 401
    fresh = client.post("/auth/login", json={"email": "admin@example.com", "password": "new-admin-pass"})
    assert fresh.status_code == 200
