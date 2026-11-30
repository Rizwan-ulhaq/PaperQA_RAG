"""Second-stage reranking of retrieved chunks.

When sentence-transformers is installed, a cross-encoder scores each
(query, chunk) pair jointly. Without it, a lexical reranker scores chunks by
weighted query-term overlap, favouring chunks that cover more of the query
and mention its rarer terms. Both sit behind the same protocol.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@runtime_checkable
class Reranker(Protocol):
    """Anything that can reorder candidate chunk indices for a query."""

    name: str

    def rerank(
        self, query: str, chunks: list[Chunk], indices: list[int]
    ) -> list[int]:
        """Return the given indices reordered, most relevant first."""
        ...


class CrossEncoderReranker:
    """Joint query-passage scoring with a cross-encoder model."""

    name = "cross-encoder"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[Chunk], indices: list[int]) -> list[int]:
        if not indices:
            return []
        pairs = [(query, chunks[i].text) for i in indices]
        scores = self._model.predict(pairs)
        order = sorted(range(len(indices)), key=lambda j: -float(scores[j]))
        return [indices[j] for j in order]


class LexicalReranker:
    """Rerank by IDF-weighted query term coverage in each chunk."""

    name = "lexical"

    def rerank(self, query: str, chunks: list[Chunk], indices: list[int]) -> list[int]:
        if not indices:
            return []
        query_terms = set(_tokens(query))
        if not query_terms:
            return list(indices)
        # Rarer query terms (across the candidate set) count for more.
        doc_freq: Counter = Counter()
        candidate_tokens: dict[int, Counter] = {}
        for i in indices:
            counts = Counter(_tokens(chunks[i].text))
            candidate_tokens[i] = counts
            for term in query_terms & set(counts):
                doc_freq[term] += 1
        n = len(indices)

        def score(i: int) -> float:
            counts = candidate_tokens[i]
            total = 0.0
            for term in query_terms:
                freq = counts.get(term, 0)
                if freq:
                    idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                    total += idf * (1.0 + math.log(freq))
            coverage = len(query_terms & set(counts)) / len(query_terms)
            return total * (0.5 + coverage)

        return sorted(indices, key=lambda i: -score(i))


def cross_encoder_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def get_reranker(backend: str = "auto", model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Reranker:
    """Pick a reranker: cross-encoder when available, lexical otherwise."""
    if backend == "lexical":
        return LexicalReranker()
    if backend == "cross-encoder":
        return CrossEncoderReranker(model_name)
    if backend == "auto":
        if cross_encoder_available():
            return CrossEncoderReranker(model_name)
        return LexicalReranker()
    raise ValueError(f"Unknown reranker backend: {backend!r}")
