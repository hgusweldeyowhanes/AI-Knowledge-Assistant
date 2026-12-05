from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "embedding_model" in body


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert b"AI Knowledge Assistant" in response.content
