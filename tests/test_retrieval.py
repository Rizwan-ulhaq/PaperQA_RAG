import numpy as np

from paperqa_rag.chunking import Chunk
from paperqa_rag.embeddings import TfidfEmbedder
from paperqa_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from paperqa_rag.store import VectorStore


def _chunks() -> list[Chunk]:
    texts = [
        "The transformer model achieved strong accuracy on the classification "
        "task using attention mechanisms over image patches.",
        "Cooking rice requires boiling water and a covered pot, then resting "
        "the grains for twenty minutes before serving.",
        "Recurrent networks process sequences step by step, carrying a "
        "hidden state across time steps to model temporal dependencies.",
    ]
    return [
        Chunk(chunk_id=f"doc{i}.md#p1-0", source=f"doc{i}.md", title=f"Doc {i}",
              page=1, text=text)
        for i, text in enumerate(texts)
    ]


def _dense(chunks) -> DenseRetriever:
    embedder = TfidfEmbedder()
    embedder.fit([c.text for c in chunks])
    store = VectorStore()
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    return DenseRetriever(store, embedder)


def test_bm25_finds_keyword_document():
    chunks = _chunks()
    retriever = BM25Retriever(chunks)
    results = retriever.search("hidden state sequences", top_k=3)
    assert results
    assert results[0][0] == 2


def test_dense_finds_matching_document():
    chunks = _chunks()
    dense = _dense(chunks)
    results = dense.search(
        "Which network carries a hidden state across time steps in a "
        "sequence?",
        top_k=3,
    )
    assert results
    assert results[0][0] == 2
    results = dense.search("attention mechanisms classification accuracy", top_k=3)
    assert results[0][0] == 0


def test_hybrid_fuses_both_rankings():
    chunks = _chunks()
    hybrid = HybridRetriever(dense=_dense(chunks), bm25=BM25Retriever(chunks))
    results = hybrid.search("hidden state time steps", top_k=3)
    indices = [index for index, _ in results]
    assert indices[0] == 2
    assert len(indices) == len(set(indices))
    assert all(isinstance(score, float) for _, score in results)


def test_vector_store_roundtrip(tmp_path):
    chunks = _chunks()
    embedder = TfidfEmbedder()
    embedder.fit([c.text for c in chunks])
    store = VectorStore()
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 3
    assert loaded.chunks[1].source == "doc1.md"
    hits = loaded.search(embedder.embed(["boiling water rice"])[0], top_k=1)
    assert hits[0][0] == 1
    assert isinstance(hits[0][1], float)
    assert not np.isnan(hits[0][1])
