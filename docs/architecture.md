# Architecture

PaperQA_RAG answers questions over a document collection in six stages.
Each stage is a separate module under `src/paperqa_rag/`, and each stage
has a fully working offline implementation with an optional heavier backend
that activates when its package is installed.

## Pipeline stages

1. **Ingestion** (`ingestion.py`) — loads `.txt`, `.md` and `.pdf` files
   into `Document` records that keep source file, title and page number.
   Directory loading delegates to LangChain's `DirectoryLoader` when
   LangChain is present and uses a built-in loader otherwise. PDFs are read
   page by page with `pypdf`, so citations can name the page.

2. **Chunking** (`chunking.py`) — splits documents into retrievable chunks
   along sentence boundaries. The spaCy sentencizer provides the boundaries
   when spaCy is installed; a regular-expression splitter covers the
   offline case. Sentences are packed up to a 900-character budget with a
   120-character overlap of trailing sentences carried into the next chunk.

3. **Embedding** (`embeddings.py`) — chunks are embedded either with a
   sentence-transformers model (dense semantic vectors) or with TF-IDF over
   the indexed corpus. Vectors are L2-normalized and stored in a NumPy
   matrix (`store.py`) with exact cosine-similarity search; the index
   persists to disk as a pickle plus JSON metadata.

4. **Retrieval** (`retrieval.py`) — two retrievers run in parallel: BM25
   keyword search (the `rank_bm25` package, or the built-in Okapi BM25)
   and dense vector search. Their rankings are merged with weighted
   reciprocal rank fusion, so a chunk ranked highly by either method
   surfaces, and chunks ranked by both surface first.

5. **Reranking** (`reranking.py`) — the fused candidate list is reordered
   by a cross-encoder when sentence-transformers is available, and by an
   IDF-weighted lexical scorer otherwise.

6. **Answer composition** (`generation.py`) — the answer is assembled from
   the strongest sentences of the top chunks, each with a numbered citation
   to its source file, page and chunk. Because the default composer is
   extractive, every sentence in the answer can be traced to a passage in
   the collection. An optional LLM path phrases answers from the same
   evidence when an API key is configured.

## Design choices

- **Sentence-aware chunking over fixed windows.** Fixed character windows
  cut sentences in half and mix unrelated claims into one chunk.
  Sentence packing keeps each chunk a coherent set of complete statements,
  which improves both retrieval precision and the readability of cited
  excerpts.

- **Hybrid retrieval with rank fusion.** Dense embeddings handle
  paraphrases but can miss exact terms such as model names and dataset
  names; BM25 catches those but misses synonyms. Reciprocal rank fusion
  combines the two rankings without needing their scores to be on the same
  scale, and the fusion weights are configurable in `Settings`.

- **Citation grounding by construction.** The extractive composer only
  emits sentences that exist in retrieved chunks, so hallucinated
  references are impossible in the default path: each citation resolves to
  a stored chunk with a source file and page.

- **Offline-first backends.** Every stage degrades to a dependency-light
  implementation (TF-IDF embeddings, built-in BM25, lexical reranking,
  extractive answers), so the system and its test suite run without model
  downloads or API keys. Installing the full requirements upgrades each
  stage in place.

## Evaluation

`evaluation.py` scores the retrieval stage against a benchmark of
questions with a known source document and expected answer keywords:
hit rate@k and MRR measure whether the right document is found and how
highly it ranks; context precision measures how much of the retrieved
context comes from the expected source; context recall measures whether
the retrieved context covers the keywords a correct answer needs. The
shipped benchmark lives in `examples/questions.json` and runs over
"Attention Is All You Need" (arXiv:1706.03762), which
`examples/download_paper.sh` fetches into `examples/papers/`; downloaded
papers are kept out of version control.
