from app.utils.chunking import recursive_split
from app.services.retrieval import _bm25_scores


def test_recursive_split_respects_size():
    text = ("Paragraph one talks about remote work.\n\n" * 40) + "End."
    chunks = recursive_split(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 280 for c in chunks)


def test_empty_split():
    assert recursive_split("   ") == []


def test_bm25_ranks_relevant_doc_higher():
    docs = [
        "The cafeteria serves pizza on Fridays.",
        "Employees may work remotely up to 3 days per week.",
        "Laptops must use full-disk encryption.",
    ]
    scores = _bm25_scores("How many remote days per week?", docs)
    assert scores.argmax() == 1
