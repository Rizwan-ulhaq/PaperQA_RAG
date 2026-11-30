"""Configuration for the PaperQA_RAG pipeline.

All tunables live in one dataclass so the pipeline, the CLI and the API
service share a single source of truth. Settings can be overridden through
environment variables prefixed with ``PAPERQA_``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    """Runtime settings for indexing and question answering."""

    # Chunking
    chunk_size: int = 900  # target chunk length in characters
    chunk_overlap: int = 120  # characters of trailing context carried over

    # Retrieval
    top_k: int = 5  # chunks returned to the answer stage
    candidate_k: int = 20  # candidates fetched per retriever before fusion
    dense_weight: float = 0.6  # weight of the dense retriever in fusion
    bm25_weight: float = 0.4  # weight of the BM25 retriever in fusion
    rrf_k: int = 60  # reciprocal rank fusion constant

    # Embeddings: "auto" prefers transformer embeddings and falls back to
    # TF-IDF; "transformer" and "tfidf" force a specific backend.
    embedding_backend: str = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Reranking: "auto" uses a cross-encoder when available.
    reranker_backend: str = "auto"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True

    # Storage
    index_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("PAPERQA_INDEX_DIR", "data/index")
        )
    )

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings, honouring PAPERQA_* environment overrides."""
        settings = cls()
        if value := os.environ.get("PAPERQA_TOP_K"):
            settings.top_k = int(value)
        if value := os.environ.get("PAPERQA_EMBEDDING_BACKEND"):
            settings.embedding_backend = value
        if value := os.environ.get("PAPERQA_INDEX_DIR"):
            settings.index_dir = Path(value)
        return settings
