"""FastAPI application: offline RAG-style document Q&A.

Run locally:
    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000/docs for interactive API docs.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .rag import compose_answer
from .schemas import (
    AskRequest,
    AskResponse,
    DocumentCreate,
    DocumentCreated,
    DocumentOut,
    SourcePassage,
    StatsResponse,
)
from .seed import SEED_DOCUMENTS
from .store import Document, DocumentStore


def _to_out(doc: Document) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        source=doc.source,
        character_count=len(doc.text),
        chunk_count=len(doc.chunks),
    )


def create_app(store: DocumentStore | None = None, seed: bool = True) -> FastAPI:
    """Application factory (tests inject their own store)."""
    app = FastAPI(
        title="RAG Document Q&A API",
        description=(
            "Offline Retrieval-Augmented Generation style document Q&A. "
            "Documents are chunked and indexed with TF-IDF; questions "
            "retrieve the most similar passages by cosine similarity and "
            "answers are composed extractively with citations. "
            "No external API keys or LLM calls."
        ),
        version=__version__,
    )
    # Permissive CORS for local development/demo use only.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if store is None:
        store = DocumentStore()
    if seed and store.document_count == 0:
        for item in SEED_DOCUMENTS:
            store.add(title=item["title"], text=item["text"], source=item["source"])
    app.state.store = store

    @app.get("/", tags=["meta"])
    def root() -> dict:
        return {
            "service": "RAG Document Q&A API",
            "version": __version__,
            "docs": "/docs",
            "retrieval": "TF-IDF + cosine similarity",
            "answer_mode": "extractive with citations (no LLM)",
        }

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        return {"status": "ok", "documents": store.document_count}

    @app.post(
        "/documents",
        response_model=DocumentCreated,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    def add_document(payload: DocumentCreate) -> DocumentCreated:
        doc = store.add(title=payload.title, text=payload.text, source=payload.source)
        return DocumentCreated(**_to_out(doc).model_dump())

    @app.get("/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents() -> list[DocumentOut]:
        return [_to_out(doc) for doc in store.list()]

    @app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"])
    def delete_document(document_id: int) -> None:
        if not store.delete(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")

    @app.post("/ask", response_model=AskResponse, tags=["qa"])
    def ask(payload: AskRequest) -> AskResponse:
        hits = store.search(payload.question, top_k=payload.top_k)
        answer, grounded, used = compose_answer(payload.question, hits)
        return AskResponse(
            question=payload.question,
            answer=answer,
            grounded=grounded,
            sources=[
                SourcePassage(
                    document_id=hit.document.id,
                    document_title=hit.document.title,
                    chunk_index=hit.chunk_index,
                    score=hit.score,
                    passage=hit.passage,
                )
                for hit in used
            ],
        )

    @app.get("/stats", response_model=StatsResponse, tags=["meta"])
    def stats() -> StatsResponse:
        return StatsResponse(
            document_count=store.document_count,
            chunk_count=store.chunk_count,
            vocabulary_size=store.vocabulary_size,
            total_characters=store.total_characters,
        )

    return app


# Seed unless explicitly disabled (useful for a clean production start).
app = create_app(seed=os.getenv("RAG_SEED_DOCUMENTS", "true").lower() != "false")
