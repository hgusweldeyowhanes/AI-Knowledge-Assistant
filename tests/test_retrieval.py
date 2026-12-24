import numpy as np
import pytest

from app.core.config import get_settings
from app.db import vector_store
from app.services.ingestion import ingest_file
from app.services.retrieval import retrieve


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "store.sqlite3"))
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path / "docs"))
    get_settings.cache_clear()
    settings = get_settings()
    settings.store_path = tmp_path / "store.sqlite3"
    settings.documents_dir = tmp_path / "docs"
    settings.documents_dir.mkdir(parents=True, exist_ok=True)

    def fake_embed(texts):
        vecs = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            vec = rng.normal(size=32).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-8
            vecs.append(vec)
        return np.vstack(vecs)

    monkeypatch.setattr("app.services.ingestion.embed_texts", fake_embed)
    monkeypatch.setattr("app.services.retrieval.embed_query", lambda q: fake_embed([q])[0])
    vector_store.init_db()
    return tmp_path


def test_ingest_and_retrieve(isolated_store, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(
        "Employees may work remotely up to 3 days per week.\n\nPTO is 20 days.",
        encoding="utf-8",
    )
    result = ingest_file(path, "policy.md")
    assert result["chunks"] >= 1
    hits = retrieve("How many remote days?", top_k=2)
    assert hits
    assert hits[0]["document"] == "policy.md"


def test_retrieve_stays_inside_workspace(isolated_store, tmp_path):
    other = tmp_path / "secret.md"
    other.write_text("The launch code is hidden in the vault.", encoding="utf-8")
    ingest_file(other, "secret.md", workspace_id="workspace-b")
    hits = retrieve("What is the launch code?", top_k=2, workspace_id="workspace-a")
    assert hits == []
