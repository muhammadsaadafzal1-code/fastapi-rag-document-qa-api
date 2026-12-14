"""Pydantic request/response schemas."""

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200, examples=["FastAPI Notes"])
    text: str = Field(
        ...,
        min_length=20,
        max_length=100_000,
        examples=["FastAPI is a modern Python web framework for building APIs."],
    )
    source: str | None = Field(default=None, max_length=500, examples=["notes.md"])


class DocumentOut(BaseModel):
    id: int
    title: str
    source: str | None
    character_count: int
    chunk_count: int


class DocumentCreated(DocumentOut):
    message: str = "Document indexed."


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        examples=["What is FastAPI used for?"],
    )
    top_k: int = Field(default=3, ge=1, le=10)


class SourcePassage(BaseModel):
    document_id: int
    document_title: str
    chunk_index: int
    score: float = Field(..., description="Cosine similarity between question and chunk (0-1).")
    passage: str


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool = Field(
        ...,
        description="True when relevant passages were retrieved to compose the answer.",
    )
    sources: list[SourcePassage]


class StatsResponse(BaseModel):
    document_count: int
    chunk_count: int
    vocabulary_size: int
    total_characters: int
    retrieval: str = "TF-IDF (scikit-learn) + cosine similarity"
    answer_mode: str = "extractive (cited passages, no LLM)"
