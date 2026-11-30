"""PaperQA_RAG: intelligent document retrieval and question answering.

A retrieval-augmented generation pipeline over research papers and other
documents. Documents are chunked along sentence boundaries, indexed with a
hybrid of dense transformer embeddings and BM25 keyword retrieval, reranked,
and answered with citations that point back to the exact source passages.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
