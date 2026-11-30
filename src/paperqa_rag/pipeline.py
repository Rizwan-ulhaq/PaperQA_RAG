"""The PaperQA pipeline: index documents, then answer questions.

Indexing loads documents, chunks them along sentence boundaries, embeds the
chunks and builds the BM25 index. Asking a question runs hybrid retrieval,
reranks the candidates, and composes a citation-grounded answer.
"""

from __future__ import annotations

from pathlib import Path

from .chunking import SentenceChunker
from .config import Settings
from .embeddings import Embedder, TfidfEmbedder, get_embedder
from .generation import Answer, AnswerComposer
from .ingestion import load_documents
from .reranking import Reranker, get_reranker
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .store import VectorStore


class PaperQAPipeline:
    """End-to-end retrieval and question answering over a document set."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.chunker = SentenceChunker(
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        self.embedder: Embedder = get_embedder(
            self.settings.embedding_backend, self.settings.embedding_model
        )
        self.store = VectorStore()
        self.composer = AnswerComposer()
        self._bm25: BM25Retriever | None = None
        self._hybrid: HybridRetriever | None = None
        self._reranker: Reranker | None = None

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def index_documents(self, paths: list[str | Path]) -> int:
        """Load, chunk and index documents. Returns the chunk count."""
        documents = load_documents([Path(p) for p in paths])
        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError("No indexable text found in the given paths.")
        if isinstance(self.embedder, TfidfEmbedder):
            self.embedder.fit([chunk.text for chunk in chunks])
        embeddings = self.embedder.embed([chunk.text for chunk in chunks])
        self.store = VectorStore()
        self.store.add(chunks, embeddings)
        self._build_retrievers()
        return len(chunks)

    def _build_retrievers(self) -> None:
        dense = DenseRetriever(self.store, self.embedder)
        self._bm25 = BM25Retriever(self.store.chunks)
        self._hybrid = HybridRetriever(
            dense=dense,
            bm25=self._bm25,
            dense_weight=self.settings.dense_weight,
            bm25_weight=self.settings.bm25_weight,
            rrf_k=self.settings.rrf_k,
        )
        self._reranker = (
            get_reranker(self.settings.reranker_backend, self.settings.reranker_model)
            if self.settings.use_reranker
            else None
        )

    def save_index(self, directory: str | Path | None = None) -> Path:
        target = Path(directory) if directory else self.settings.index_dir
        self.store.save(target)
        return target

    def load_index(self, directory: str | Path | None = None) -> None:
        target = Path(directory) if directory else self.settings.index_dir
        self.store = VectorStore.load(target)
        if isinstance(self.embedder, TfidfEmbedder):
            # The TF-IDF vocabulary must match the indexed corpus.
            self.embedder.fit([chunk.text for chunk in self.store.chunks])
        self._build_retrievers()

    # ------------------------------------------------------------------
    # Question answering
    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list[int]:
        """Return ranked chunk indices for a question."""
        if self._hybrid is None:
            raise RuntimeError("No index loaded. Call index_documents first.")
        k = top_k or self.settings.top_k
        ranked = self._hybrid.search(
            question, top_k=max(k, self.settings.candidate_k),
            candidate_k=self.settings.candidate_k,
        )
        indices = [index for index, _score in ranked]
        if self._reranker is not None and indices:
            indices = self._reranker.rerank(question, self.store.chunks, indices)
        return indices[:k]

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        indices = self.retrieve(question, top_k=top_k)
        chunks = [self.store.chunks[i] for i in indices]
        return self.composer.compose(question, chunks)
