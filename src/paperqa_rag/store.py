"""In-memory vector store with disk persistence.

Chunk embeddings live in a single NumPy matrix; search is an exact cosine
similarity scan, which is the right tool at the scale of a personal or lab
paper collection. The index is persisted as a pickle of the matrix plus a
JSON sidecar with chunk metadata, so it can be reloaded without
re-embedding.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    """Exact cosine-similarity search over chunk embeddings."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if embeddings.shape[0] != len(chunks):
            raise ValueError("embeddings and chunks length mismatch")
        self.chunks.extend(chunks)
        if self.embeddings is None:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, cosine_score) pairs, best first."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        scores = self.embeddings @ query_vector
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "embeddings.pkl", "wb") as handle:
            pickle.dump(self.embeddings, handle)
        metadata = [asdict(chunk) for chunk in self.chunks]
        with open(directory / "chunks.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        store = cls()
        with open(directory / "embeddings.pkl", "rb") as handle:
            store.embeddings = pickle.load(handle)
        with open(directory / "chunks.json", encoding="utf-8") as handle:
            metadata = json.load(handle)
        store.chunks = [Chunk(**entry) for entry in metadata]
        return store
