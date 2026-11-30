"""Retrieval: BM25 keyword search, dense vector search, and hybrid fusion.

The hybrid retriever runs both retrievers, then merges their rankings with
reciprocal rank fusion (RRF), weighted by the configured dense/BM25
weights. BM25 uses the ``rank_bm25`` package when installed and a built-in
Okapi BM25 implementation otherwise, so keyword retrieval never depends on
optional packages.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .chunking import Chunk
from .embeddings import Embedder
from .store import VectorStore

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Okapi:
    """Okapi BM25 over a fixed corpus, implemented in-module."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus_tokens
        self.doc_len = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_len) / max(len(corpus_tokens), 1)
        self.doc_freqs: list[Counter] = [Counter(doc) for doc in corpus_tokens]
        df: Counter = Counter()
        for doc in corpus_tokens:
            for term in set(doc):
                df[term] += 1
        n = len(corpus_tokens)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.corpus)
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freqs in enumerate(self.doc_freqs):
                freq = freqs.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (
                    1 - self.b + self.b * self.doc_len[i] / max(self.avgdl, 1e-9)
                )
                scores[i] += idf * (freq * (self.k1 + 1)) / denom
        return scores


def _build_bm25(corpus_tokens: list[list[str]]):
    try:
        from rank_bm25 import BM25Okapi as RankBM25

        return RankBM25(corpus_tokens)
    except ImportError:
        return BM25Okapi(corpus_tokens)


class BM25Retriever:
    """Keyword retrieval over chunk text."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = _build_bm25([tokenize(chunk.text) for chunk in chunks])

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [(i, float(scores[i])) for i in order if scores[i] > 0.0]


class DenseRetriever:
    """Semantic retrieval over the vector store."""

    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        vector = self.embedder.embed([query])[0]
        return self.store.search(vector, top_k)


class HybridRetriever:
    """Weighted reciprocal rank fusion of BM25 and dense rankings."""

    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int, candidate_k: int = 20) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for results, weight in (
            (self.dense.search(query, candidate_k), self.dense_weight),
            (self.bm25.search(query, candidate_k), self.bm25_weight),
        ):
            for rank, (index, _score) in enumerate(results, start=1):
                fused[index] = fused.get(index, 0.0) + weight / (self.rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda item: -item[1])
        return ranked[:top_k]
