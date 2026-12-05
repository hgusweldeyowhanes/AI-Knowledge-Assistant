"""Heuristic RAG evaluation (no paid LLM required)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.config import ROOT
from app.services.generation import generate_answer
from app.services.retrieval import retrieve


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9$]+", text.lower()))


def evaluate(path: Path | None = None) -> dict:
    questions = json.loads((path or ROOT / "data" / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    faithfulness = []
    relevancy = []
    precision = []
    hits = []
    rows = []
    for item in questions:
        chunks = retrieve(item["question"], top_k=4)
        answer, _model = generate_answer(item["question"], chunks)
        context = " ".join(c["text"] for c in chunks)
        ans_tok = _tokens(answer)
        ctx_tok = _tokens(context)
        exp_tok = _tokens(item["expected"])
        q_tok = _tokens(item["question"])
        faith = len(ans_tok & ctx_tok) / max(len(ans_tok), 1)
        rel = len(ans_tok & q_tok) / max(len(q_tok), 1)
        prec = len(exp_tok & ctx_tok) / max(len(exp_tok), 1)
        hit = len(exp_tok & ans_tok) / max(len(exp_tok), 1)
        faithfulness.append(faith)
        relevancy.append(rel)
        precision.append(prec)
        hits.append(hit)
        rows.append(
            {
                "question": item["question"],
                "expected": item["expected"],
                "answer": answer,
                "faithfulness": round(faith, 3),
                "relevancy": round(rel, 3),
                "context_precision": round(prec, 3),
            }
        )
    n = max(len(questions), 1)
    summary = {
        "n": len(questions),
        "faithfulness": round(sum(faithfulness) / n, 3),
        "answer_relevancy": round(sum(relevancy) / n, 3),
        "context_precision": round(sum(precision) / n, 3),
        "expected_overlap": round(sum(hits) / n, 3),
        "rows": rows,
    }
    out = ROOT / "data" / "evaluation" / "last_run.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = evaluate()
    print(
        json.dumps(
            {k: result[k] for k in ("n", "faithfulness", "answer_relevancy", "context_precision", "expected_overlap")},
            indent=2,
        )
    )
