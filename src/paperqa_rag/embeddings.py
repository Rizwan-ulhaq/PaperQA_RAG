"""Text embeddings with two interchangeable backends.

``TransformerEmbedder`` uses sentence-transformers when the package is
installed and produces dense semantic vectors. ``TfidfEmbedder`` uses
scikit-learn's TF-IDF vectorizer and needs no downloads, so the pipeline
runs fully offline. ``get_embedder`` selects between them.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn texts into a float matrix."""

    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, dim) float32 array of L2-normalized rows."""
        ...


class TransformerEmbedder:
    """Dense embeddings from a sentence-transformers model."""

    name = "transformer"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class TfidfEmbedder:
    """TF-IDF embeddings fitted on the indexed corpus.

    The vectorizer must be fitted on the document chunks before queries are
    embedded, so query and document vectors share one vocabulary.
    """

    name = "tfidf"

    def __init__(self, max_features: int = 20000):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            sublinear_tf=True,
            lowercase=True,
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self._vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        matrix = self._vectorizer.transform(texts)
        dense = matrix.toarray().astype(np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return dense / norms


def transformer_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def get_embedder(
    backend: str = "auto",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Embedder:
    """Pick an embedder: transformer when available, TF-IDF otherwise."""
    if backend == "tfidf":
        return TfidfEmbedder()
    if backend == "transformer":
        return TransformerEmbedder(model_name)
    if backend == "auto":
        if transformer_available():
            return TransformerEmbedder(model_name)
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedding backend: {backend!r}")
