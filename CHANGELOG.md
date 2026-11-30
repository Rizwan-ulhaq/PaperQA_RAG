# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-11-30

Initial release.

- Document ingestion for text, Markdown and PDF sources, with LangChain
  directory loading when LangChain is installed
- Sentence-aware chunking using the spaCy sentencizer, with a built-in
  fallback splitter
- Dense transformer embeddings with an offline TF-IDF backend
- Hybrid retrieval fusing BM25 keyword search and dense search through
  reciprocal rank fusion
- Cross-encoder reranking with a lexical fallback
- Citation-grounded answer composition that works fully offline, with an
  optional LLM phrasing path
- Benchmark evaluation: hit rate@k, MRR, context precision and context
  recall
- Command-line interface (`paperqa index`, `paperqa ask`,
  `paperqa evaluate`) and a FastAPI service
- An eight-question benchmark under `examples/`, run over "Attention Is
  All You Need" (arXiv:1706.03762), fetched at setup time by
  `examples/download_paper.sh` rather than committed to the repository
