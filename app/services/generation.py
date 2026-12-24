from __future__ import annotations

import re

from app.core.config import get_settings
from app.db import vector_store

SYSTEM_PROMPT = """You are a helpful assistant. Answer the question based only on the following context.
If the answer is not in the context, say "I don't have enough information."
Cite sources as [Source: filename, page X] when a page is known, otherwise [Source: filename].
"""

COMPARE_HINT = (
    "Multiple documents are in scope. Compare and contrast what each document says. "
    "Call out agreements and differences explicitly, naming each filename."
)


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        page = f", page {chunk['page']}" if chunk.get("page") else ""
        blocks.append(f"[{index}] {chunk['document']}{page}\n{chunk['text']}")
    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    chunks: list[dict],
    session_id: str | None = None,
    compare: bool = False,
    workspace_id: str | None = None,
) -> tuple[str, str]:
    settings = get_settings()
    if not chunks:
        return "I don't have enough information.", "none"
    history = (
        vector_store.session_history(session_id, workspace_id=workspace_id) if session_id else []
    )
    if settings.openai_api_key:
        return _openai_answer(question, chunks, history, compare=compare), settings.llm_model
    if settings.ollama_base_url:
        return _ollama_answer(question, chunks, history, compare=compare), settings.ollama_model
    return _extractive_answer(question, chunks, compare=compare), "extractive-grounded"


def _prompt(question: str, chunks: list[dict], history: list[dict], compare: bool = False) -> str:
    prior = ""
    if history:
        turns = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        prior = f"Conversation so far:\n{turns}\n\n"
    compare_block = f"{COMPARE_HINT}\n\n" if compare else ""
    return (
        f"{SYSTEM_PROMPT}\n\n{compare_block}{prior}Context:\n{build_context(chunks)}\n\n"
        f"Question: {question}\n\nAnswer with citations:"
    )


def _openai_answer(
    question: str, chunks: list[dict], history: list[dict], compare: bool = False
) -> str:
    from openai import OpenAI

    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key or None, base_url=settings.openai_base_url or None)
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": _prompt(question, chunks, history, compare=compare)}],
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


def _ollama_answer(
    question: str, chunks: list[dict], history: list[dict], compare: bool = False
) -> str:
    import json
    import urllib.request

    settings = get_settings()
    payload = json.dumps(
        {
            "model": settings.ollama_model,
            "prompt": _prompt(question, chunks, history, compare=compare),
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(
        settings.ollama_base_url.rstrip("/") + "/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    return (data.get("response") or "").strip()


_STOP = {
    "how", "many", "can", "the", "a", "an", "of", "to", "for", "in", "on", "is",
    "are", "what", "does", "do", "per", "and", "or", "a", "be", "with",
}
_GENERIC = {"day", "days", "employee", "employees", "work", "company", "time"}


def _terms(text: str) -> set[str]:
    terms = set()
    for term in re.findall(r"[a-z0-9]+", text.lower()):
        if term.endswith("ly") and len(term) > 4:
            term = term[:-2]
        if term.endswith("s") and len(term) > 3:
            term = term[:-1]
        if term not in _STOP:
            terms.add(term)
    return terms


def _extractive_answer(question: str, chunks: list[dict], compare: bool = False) -> str:
    q_terms = _terms(question)
    distinctive = q_terms - _GENERIC
    by_doc: dict[str, list[tuple[float, str, dict]]] = {}
    for chunk in chunks:
        doc = chunk["document"]
        by_doc.setdefault(doc, [])
        for sent in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            sent = sent.strip()
            if len(sent) < 20:
                continue
            terms = _terms(sent)
            if distinctive and not (distinctive & terms):
                continue
            overlap = len(q_terms & terms) / max(len(q_terms), 1)
            by_doc[doc].append((overlap, sent, chunk))

    for doc in by_doc:
        by_doc[doc].sort(key=lambda item: item[0], reverse=True)

    docs = [d for d, rows in by_doc.items() if rows and rows[0][0] >= 0.15]
    if not docs:
        return "I don't have enough information."

    if compare and len(docs) >= 2:
        parts = []
        for doc in docs[:4]:
            overlap, sent, chunk = by_doc[doc][0]
            page = f", page {chunk['page']}" if chunk.get("page") else ""
            parts.append(f"**{doc}**: {sent} [Source: {doc}{page}]")
        return "Comparison across selected documents:\n\n" + "\n\n".join(parts)

    # Single-doc or non-compare: keep prior extractive behavior
    scored: list[tuple[float, str, dict]] = []
    for rows in by_doc.values():
        scored.extend(rows)
    scored.sort(key=lambda item: item[0], reverse=True)
    used = []
    citations = []
    for overlap, sent, chunk in scored:
        if overlap < 0.28 and used:
            break
        if sent in used:
            continue
        used.append(sent)
        page = f", page {chunk['page']}" if chunk.get("page") else ""
        citations.append(f"[Source: {chunk['document']}{page}]")
        if len(used) >= 2:
            break
    unique_cites = list(dict.fromkeys(citations))
    return " ".join(used) + " " + " ".join(unique_cites)


def suggest_follow_ups(question: str, chunks: list[dict], limit: int = 3) -> list[str]:
    """Offline heuristic follow-ups from retrieved chunk headings / key lines."""
    if not chunks:
        return []
    q_lower = question.lower().strip()
    candidates: list[str] = []

    heading_re = re.compile(r"^(#{1,6}\s+.+|[A-Z][A-Za-z0-9 /&-]{8,80})$")
    for chunk in chunks:
        text = chunk.get("text") or ""
        doc = chunk.get("document") or "the document"
        for line in text.splitlines():
            line = line.strip().lstrip("#").strip()
            if not line or len(line) < 8 or len(line) > 90:
                continue
            if heading_re.match(line) or line.endswith(":"):
                topic = line.rstrip(":").strip()
                if topic.lower() in q_lower:
                    continue
                candidates.append(f"What does {doc} say about {topic}?")

        # Fallback: pull a distinctive noun-ish phrase from the chunk
        words = re.findall(r"[A-Za-z][A-Za-z-]{3,}", text)
        skip = {
            "that", "this", "with", "from", "have", "been", "will", "your",
            "their", "about", "which", "when", "where", "what", "employee",
            "company", "northwind", "policy", "policies",
        }
        for word in words:
            if word.lower() in skip or word.lower() in q_lower:
                continue
            if word[0].isupper() or len(word) > 6:
                candidates.append(f"Can you explain {word} in more detail?")
                break

    seen: set[str] = set()
    out: list[str] = []
    for item in candidates:
        key = item.lower()
        if key in seen or key == q_lower:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break

    if len(out) < limit:
        docs = list(dict.fromkeys(c.get("document") for c in chunks if c.get("document")))
        for doc in docs:
            filler = f"Are there related rules in {doc}?"
            if filler.lower() not in seen:
                out.append(filler)
                seen.add(filler.lower())
            if len(out) >= limit:
                break
    return out[:limit]


def build_export_markdown(
    question: str,
    answer: str,
    sources: list[dict] | None = None,
    session_messages: list[dict] | None = None,
) -> str:
    lines = ["# AI Knowledge Assistant export", ""]
    if session_messages:
        lines.append("## Conversation")
        lines.append("")
        for msg in session_messages:
            role = (msg.get("role") or "user").capitalize()
            lines.append(f"**{role}:** {msg.get('content', '').strip()}")
            lines.append("")
    else:
        lines.append("## Question")
        lines.append("")
        lines.append(question.strip())
        lines.append("")
        lines.append("## Answer")
        lines.append("")
        lines.append(answer.strip())
        lines.append("")

    if question and answer and session_messages:
        lines.append("## Latest Q&A")
        lines.append("")
        lines.append(f"**Question:** {question.strip()}")
        lines.append("")
        lines.append(answer.strip())
        lines.append("")

    if sources:
        lines.append("## Sources")
        lines.append("")
        for index, src in enumerate(sources, start=1):
            page = src.get("page")
            page_bit = f", page {page}" if page is not None else ""
            score = src.get("score")
            score_bit = f" (score {score})" if score is not None else ""
            lines.append(f"{index}. **{src.get('document', 'document')}**{page_bit}{score_bit}")
            snippet = (src.get("snippet") or "").strip()
            if snippet:
                lines.append("")
                lines.append(f"> {snippet}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def iter_answer_tokens(answer: str):
    for word in answer.split(" "):
        yield word + " "
