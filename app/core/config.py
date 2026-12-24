from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "AI Knowledge Assistant"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str = ""
    secret_key: str = "change-me-before-selling"
    admin_email: str = "admin@example.com"
    admin_password: str = "change-me-now"
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"
    min_vector_score: float = 0.18
    session_hours: int = 12

    openai_api_key: str = ""
    openai_base_url: str = ""
    llm_model: str = "gpt-4o-mini"
    ollama_base_url: str = ""
    ollama_model: str = "llama3.1"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 6
    hybrid_alpha: float = 0.7

    max_upload_mb: int = 12
    data_dir: Path = ROOT / "data"
    documents_dir: Path = ROOT / "data" / "documents"
    store_path: Path = ROOT / "data" / "store.sqlite3"

    def ensure_dirs(self) -> None:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
