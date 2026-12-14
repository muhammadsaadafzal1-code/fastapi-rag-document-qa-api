"""Document store, chunking, and the TF-IDF retrieval index.

The store keeps documents in memory and rebuilds a scikit-learn
``TfidfVectorizer`` index over all chunks whenever the collection
changes. For a portfolio-scale corpus this is simple and fast; the
index interface (``search``) is the seam where a vector database
(FAISS, pgvector, Qdrant, ...) would slot in for larger corpora.

Optional JSON persistence: set the ``RAG_DATA_FILE`` environment
variable to a path and documents are loaded from / saved to that file.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_CHUNK_CHARS = 600
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text into chunks of at most ``max_chars`` characters.

    Sentences are packed greedily so chunks stay readable; a single
    sentence longer than the limit is hard-split on word boundaries.
    """
    sentences = [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            words = sentence.split()
            piece = ""
            for word in words:
                if piece and len(piece) + 1 + len(word) > max_chars:
                    chunks.append(piece)
                    piece = word
                else:
                    piece = f"{piece} {word}".strip()
            if piece:
                current = piece
        elif current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


@dataclass
class Document:
    id: int
    title: str
    text: str
    source: str | None = None
    chunks: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.chunks:
            self.chunks = chunk_text(self.text)


@dataclass
class SearchHit:
    document: Document
    chunk_index: int
    passage: str
    score: float


class DocumentStore:
    """In-memory document collection with a TF-IDF retrieval index."""

    def __init__(self, data_file: str | None = None) -> None:
        self._documents: dict[int, Document] = {}
        self._next_id = 1
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._chunk_refs: list[tuple[int, int]] = []  # (document_id, chunk_index)
        self.data_file = data_file or os.getenv("RAG_DATA_FILE") or None
        if self.data_file:
            self._load()

    # -- CRUD ---------------------------------------------------------

    def add(self, title: str, text: str, source: str | None = None) -> Document:
        doc = Document(id=self._next_id, title=title, text=text, source=source)
        self._documents[doc.id] = doc
        self._next_id += 1
        self._rebuild_index()
        self._save()
        return doc

    def list(self) -> list[Document]:
        return [self._documents[k] for k in sorted(self._documents)]

    def get(self, document_id: int) -> Document | None:
        return self._documents.get(document_id)

    def delete(self, document_id: int) -> bool:
        if document_id not in self._documents:
            return False
        del self._documents[document_id]
        self._rebuild_index()
        self._save()
        return True

    # -- Retrieval ----------------------------------------------------

    def _rebuild_index(self) -> None:
        self._chunk_refs = []
        corpus: list[str] = []
        for doc in self.list():
            for index, chunk in enumerate(doc.chunks):
                # Title terms help retrieval for title-heavy questions.
                corpus.append(f"{doc.title}. {chunk}")
                self._chunk_refs.append((doc.id, index))
        if not corpus:
            self._vectorizer = None
            self._matrix = None
            return
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(corpus)

    def search(self, question: str, top_k: int = 3) -> list[SearchHit]:
        """Return the ``top_k`` chunks most similar to ``question``."""
        if self._vectorizer is None or self._matrix is None:
            return []
        query_vector = self._vectorizer.transform([question])
        if query_vector.nnz == 0:
            return []  # no known terms in the question
        scores = cosine_similarity(query_vector, self._matrix).flatten()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[SearchHit] = []
        for position in ranked[:top_k]:
            score = float(scores[position])
            if score <= 0:
                continue
            document_id, chunk_index = self._chunk_refs[position]
            doc = self._documents[document_id]
            hits.append(
                SearchHit(
                    document=doc,
                    chunk_index=chunk_index,
                    passage=doc.chunks[chunk_index],
                    score=round(score, 4),
                )
            )
        return hits

    # -- Stats --------------------------------------------------------

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunk_refs)

    @property
    def vocabulary_size(self) -> int:
        if self._vectorizer is None:
            return 0
        return len(self._vectorizer.vocabulary_)

    @property
    def total_characters(self) -> int:
        return sum(len(doc.text) for doc in self._documents.values())

    # -- Optional JSON persistence ------------------------------------

    def _save(self) -> None:
        if not self.data_file:
            return
        payload = [
            {"id": d.id, "title": d.title, "text": d.text, "source": d.source}
            for d in self.list()
        ]
        path = Path(self.data_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load(self) -> None:
        path = Path(self.data_file)  # type: ignore[arg-type]
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for item in payload:
            doc = Document(
                id=int(item["id"]),
                title=item["title"],
                text=item["text"],
                source=item.get("source"),
            )
            self._documents[doc.id] = doc
            self._next_id = max(self._next_id, doc.id + 1)
        self._rebuild_index()
