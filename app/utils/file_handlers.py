from __future__ import annotations

import re
from pathlib import Path

ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}


def safe_filename(name: str) -> str:
    base = Path(name or "").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    suffix = Path(cleaned).suffix.lower()
    if not cleaned or suffix not in ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
    return cleaned


def extract_pages(path: Path) -> list[tuple[int | None, str]]:
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix == ".pdf":
        return _pdf_pages(path)
    if suffix == ".docx":
        return _docx_pages(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(1, text)]


def _pdf_pages(path: Path) -> list[tuple[int | None, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((index, text))
    if not pages:
        raise ValueError("No extractable text in PDF.")
    return pages


def _docx_pages(path: Path) -> list[tuple[int | None, str]]:
    import docx

    document = docx.Document(str(path))
    text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    if not text.strip():
        raise ValueError("No extractable text in DOCX.")
    return [(None, text)]
