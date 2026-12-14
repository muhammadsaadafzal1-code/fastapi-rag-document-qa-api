"""Extractive answer composition over retrieved passages.

This module is the "generation" half of the RAG pipeline. Instead of
calling an LLM, it composes an answer from the most question-relevant
sentences inside the retrieved chunks, and every answer ships with its
sources so a reader can verify it. The function signature
``compose_answer(question, hits) -> (answer, grounded)`` is the seam
where an LLM generator (OpenAI, a local model, ...) would be plugged
in later without touching retrieval or the API layer.
"""

from __future__ import annotations

import re

from .store import SearchHit

# Below this cosine similarity a chunk is treated as not relevant.
MIN_RELEVANT_SCORE = 0.05
MAX_ANSWER_SENTENCES = 3

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "why", "how", "do", "does", "did", "in", "on", "of",
    "to", "for", "and", "or", "with", "used", "use", "using", "can",
    "should", "would", "it", "its", "this", "that", "me", "tell",
}

NO_ANSWER = (
    "I could not find relevant information in the indexed documents to "
    "answer that question. Try rephrasing, or add a document that covers it."
)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP_WORDS}


def compose_answer(question: str, hits: list[SearchHit]) -> tuple[str, bool, list[SearchHit]]:
    """Build an extractive, cited answer from retrieved hits.

    Returns ``(answer, grounded, used_hits)``. Sentences are scored by
    content-word overlap with the question, weighted by their chunk's
    retrieval score, and the best few are joined in retrieval order.
    """
    relevant = [hit for hit in hits if hit.score >= MIN_RELEVANT_SCORE]
    if not relevant:
        return NO_ANSWER, False, []

    question_words = _content_words(question)
    scored: list[tuple[float, int, str, SearchHit]] = []
    order = 0
    for hit in relevant:
        for sentence in _SENTENCE_RE.split(hit.passage):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            overlap = len(question_words & _content_words(sentence))
            score = hit.score + 0.15 * overlap
            scored.append((score, order, sentence, hit))
            order += 1

    if not scored:
        # Fall back to the top passage verbatim.
        top = relevant[0]
        return top.passage, True, [top]

    best = sorted(scored, key=lambda item: item[0], reverse=True)[:MAX_ANSWER_SENTENCES]
    # Present sentences in their original document order for readability.
    best.sort(key=lambda item: item[1])
    seen: set[str] = set()
    sentences: list[str] = []
    used: list[SearchHit] = []
    for _, _, sentence, hit in best:
        if sentence in seen:
            continue
        seen.add(sentence)
        sentences.append(sentence)
        if hit not in used:
            used.append(hit)
    return " ".join(sentences), True, used
