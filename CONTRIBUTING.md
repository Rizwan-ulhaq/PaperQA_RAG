# Contributing

Contributions are welcome — bug reports, documentation fixes, and pull
requests alike.

## Getting set up

```bash
git clone <repository-url>
cd PaperQA_RAG
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The pipeline runs offline with only the core dependencies (NumPy and
scikit-learn). The transformer embedding backend, spaCy segmentation,
LangChain loaders and the cross-encoder reranker activate automatically
when their packages are installed.

## Running the tests

```bash
pytest
```

Please make sure the full suite passes before opening a pull request, and
add tests for new behaviour where it makes sense.

## Pull requests

- Keep changes focused; one topic per pull request.
- Follow the existing module layout — ingestion, chunking, embeddings,
  retrieval, reranking, generation — rather than growing a single file.
- Update `CHANGELOG.md` for user-visible changes.
