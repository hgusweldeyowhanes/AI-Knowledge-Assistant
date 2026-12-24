from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from app.core.config import get_settings
from app.db import vector_store
from app.services.embeddings import embed_query


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    q_terms = _tokenize(query)
    tokenized = [_tokenize(doc) for doc in documents]
    n = len(tokenized)
    if n == 0:
        return np.array([], dtype=np.float32)
    avgdl = sum(len(doc) for doc in tokenized) / n
    df = Counter()
    for doc in tokenized:
        df.update(set(doc))
    scores = np.zeros(n, dtype=np.float32)
    for i, doc in enumerate(tokenized):
        tf = Counter(doc)
        dl = len(doc) or 1
        score = 0.0
        for term in q_terms:
            if tf[term] == 0:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * (tf[term] * (k1 + 1)) / (tf[term] + k1 * (1 - b + b * dl / avgdl))
        scores[i] = score
    return scores


def _minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-8:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def retrieve(
    question: str,
    top_k: int | None = None,
    source: str | None = None,
    document_ids: list[str] | None = None,
    sources: list[str] | None = None,
    workspace_id: str | None = None,
) -> list[dict]:
    settings = get_settings()
    k = top_k or settings.top_k
    chunks = vector_store.fetch_chunks(
        source=source,
        document_ids=document_ids,
        sources=sources,
        workspace_id=workspace_id,
    )
    if not chunks:
        return []
    query_vec = embed_query(question)
    matrix = np.vstack([chunk["embedding"] for chunk in chunks])
    vector_scores = matrix @ query_vec
    bm25 = _bm25_scores(question, [chunk["text"] for chunk in chunks])
    hybrid = settings.hybrid_alpha * _minmax(vector_scores) + (1 - settings.hybrid_alpha) * _minmax(bm25)

    ranked = []
    for chunk, score, v_score in zip(chunks, hybrid, vector_scores):
        ranked.append(
            {
                "chunk_id": chunk["id"],
                "document": chunk["filename"],
                "document_id": chunk.get("document_id"),
                "page": chunk["page"],
                "text": chunk["text"],
                "score": float(score),
                "vector_score": float(v_score),
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    reranked = _rerank(question, ranked[: max(k * 3, k)])
    return reranked[:k]


def _rerank(question: str, rows: list[dict]) -> list[dict]:
    q = set(_tokenize(question))
    for row in rows:
        overlap = len(q & set(_tokenize(row["text"]))) / max(len(q), 1)
        row["score"] = 0.85 * row["score"] + 0.15 * overlap
    rows.sort(key=lambda item: item["score"], reverse=True)
    return rows
