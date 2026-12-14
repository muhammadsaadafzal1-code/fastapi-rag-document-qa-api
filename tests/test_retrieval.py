"""Unit tests for chunking, retrieval, answer composition, persistence."""

import json

from app.rag import compose_answer
from app.store import DocumentStore, chunk_text


def test_chunk_text_respects_limit():
    text = " ".join(f"Sentence number {i} about backend systems." for i in range(60))
    chunks = chunk_text(text, max_chars=200)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_chunk_text_short_text_single_chunk():
    assert chunk_text("One short sentence.") == ["One short sentence."]


def test_chunk_text_long_sentence_split_on_words():
    text = " ".join(["word"] * 300) + "."
    chunks = chunk_text(text, max_chars=100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def _store_with_docs() -> DocumentStore:
    store = DocumentStore(data_file="")
    store.add(
        "Databases",
        "PostgreSQL is a relational database that supports transactions, "
        "indexes, and JSON columns. SQLite is an embedded database stored "
        "in a single file, popular for development and small applications.",
    )
    store.add(
        "Cooking",
        "To bake bread, mix flour, water, yeast, and salt, knead the dough, "
        "let it rise, and bake in a hot oven until the crust is golden.",
    )
    return store


def test_search_ranks_relevant_document_first():
    store = _store_with_docs()
    hits = store.search("Which database is stored in a single file?", top_k=2)
    assert hits
    assert hits[0].document.title == "Databases"
    assert hits[0].score > 0


def test_search_unknown_terms_returns_no_hits():
    store = _store_with_docs()
    assert store.search("quantum chromodynamics lattice gauge") == []


def test_search_empty_store():
    assert DocumentStore(data_file="").search("anything at all") == []


def test_compose_answer_uses_retrieved_sentences():
    store = _store_with_docs()
    hits = store.search("What does PostgreSQL support?", top_k=2)
    answer, grounded, used = compose_answer("What does PostgreSQL support?", hits)
    assert grounded is True
    assert "PostgreSQL" in answer
    assert used and used[0].document.title == "Databases"


def test_compose_answer_no_hits():
    answer, grounded, used = compose_answer("anything?", [])
    assert grounded is False
    assert used == []
    assert "could not find" in answer


def test_json_persistence_round_trip(tmp_path):
    data_file = tmp_path / "documents.json"
    store = DocumentStore(data_file=str(data_file))
    store.add("Persisted", "This document survives a restart because it is saved as JSON on disk.")
    assert data_file.exists()
    assert json.loads(data_file.read_text())[0]["title"] == "Persisted"

    reloaded = DocumentStore(data_file=str(data_file))
    assert reloaded.document_count == 1
    hits = reloaded.search("How is the document saved?")
    assert hits and hits[0].document.title == "Persisted"

    # IDs continue after reload instead of colliding.
    new_doc = reloaded.add("Second", "Another document added after reloading from the JSON file.")
    assert new_doc.id == 2
