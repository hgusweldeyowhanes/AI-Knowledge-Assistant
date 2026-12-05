from __future__ import annotations

import re


def recursive_split(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Recursive character splitter: paragraphs → lines → sentences → spaces."""
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", " "]
    return _split(cleaned, separators, chunk_size, overlap)


def _split(text: str, separators: list[str], chunk_size: int, overlap: int) -> list[str]:
    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep) if sep else [text]
    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = part if not current else current + sep + part
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current.strip())
        if len(part) > chunk_size:
            chunks.extend(_split(part, rest, chunk_size, overlap))
            current = ""
        else:
            current = part
    if current.strip():
        chunks.append(current.strip())
    return _apply_overlap(chunks, overlap)


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) < 2:
        return [c for c in chunks if c]
    out = [chunks[0]]
    for chunk in chunks[1:]:
        prev_tail = out[-1][-overlap:]
        merged = (prev_tail + " " + chunk).strip() if not chunk.startswith(prev_tail) else chunk
        out.append(merged if len(merged) < len(chunk) + overlap + 5 else chunk)
    return [c for c in out if c]
