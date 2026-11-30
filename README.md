# PaperQA_RAG

Intelligent document retrieval and question answering over research papers — LangChain document loading, spaCy sentence-aware chunking, transformer embeddings, hybrid BM25 + dense retrieval, reranking, and answers grounded in citations to the source passages.

## Features

- **Sentence-aware chunking** — documents are split on sentence boundaries (spaCy sentencizer, with a built-in fallback) and packed into chunks that never cut a sentence in half
- **Hybrid retrieval** — BM25 keyword search and dense vector search run together and are fused with weighted reciprocal rank fusion, so exact terms and paraphrases both surface
- **Transformer embeddings** — sentence-transformers backend when installed; an offline TF-IDF backend keeps the pipeline fully functional without model downloads
- **Reranking** — cross-encoder reranking when available, IDF-weighted lexical reranking otherwise
- **Citation-grounded answers** — every answer sentence carries a numbered citation to its source file, page and chunk; the default extractive composer works fully offline
- **Benchmark evaluation** — hit rate@k, MRR, context precision and context recall against a question set with known source documents
- **Two interfaces** — a `paperqa` command-line tool and a FastAPI service (`app.py`)
- **PDF, Markdown and text** ingestion, page by page for PDFs so citations can name the page

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Index the sample papers (25 chunks)
paperqa index examples/papers

# Ask a question
paperqa ask "What classification accuracy and Dice score did the hybrid cascaded framework achieve for gastric cancer?"

# Or serve the API
uvicorn app:app --port 8000
```

Only NumPy and scikit-learn are strictly required: with just those installed, the pipeline runs end to end offline using the TF-IDF embedding backend, the built-in BM25 implementation and the lexical reranker. Installing the full requirements enables the transformer embeddings, spaCy segmentation, LangChain loaders and cross-encoder reranking, each of which activates automatically.

The CLI also runs without installation as `python -m paperqa_rag` with `src` on `PYTHONPATH`.

## Example Output

Indexed over the four sample papers in `examples/papers/`:

```text
$ paperqa ask "What classification accuracy and Dice score did the hybrid cascaded framework achieve for gastric cancer?"

Answer: An ablation study showed that removing the vision transformer reduced accuracy by
2.8 points, and removing the cascade's region proposal stage reduced the Dice score by
0.04, confirming that both components contribute. [1] The hybrid cascaded framework
achieved an overall classification accuracy of 96.2 percent, with per-class F1 scores
above 0.93 for every category and 0.95 for early gastric cancer. [2] Compared with a
ResNet-101 baseline and a standalone transformer baseline, the hybrid model improved
accuracy by 3.1 and 1.9 points respectively. [3] This work presents a hybrid cascaded
deep learning framework that couples convolutional networks with a vision transformer
for the multiclass classification and segmentation of gastric cancer in endoscopic
images. [4] On a curated multi-centre endoscopic dataset, the proposed framework
achieved a classification accuracy of 96.2 percent and a mean Dice coefficient of 0.91
for lesion segmentation, outperforming single-stage convolutional baselines. [5]

Sources:
  [1] gastric_cancer_endoscopy.md, page 1
  [2] gastric_cancer_endoscopy.md, page 1
  [3] gastric_cancer_endoscopy.md, page 1
  [4] gastric_cancer_endoscopy.md, page 1
  [5] gastric_cancer_endoscopy.md, page 1
```

## How It Works

1. **Ingestion** — files are loaded into documents with source, title and page metadata. Directories go through LangChain's `DirectoryLoader` when LangChain is installed.
2. **Chunking** — each document is split into sentences and packed into chunks of up to 900 characters with a 120-character overlap.
3. **Embedding** — chunks are embedded with a transformer model or TF-IDF and stored in a NumPy vector index that persists to disk.
4. **Retrieval** — BM25 and dense search each return candidates; weighted reciprocal rank fusion merges the two rankings.
5. **Reranking** — a cross-encoder (or the lexical fallback) reorders the fused candidates.
6. **Answer composition** — the strongest sentences of the top chunks form the answer, each with a citation. If an `OPENAI_API_KEY` is configured, an LLM can phrase the answer from the same retrieved evidence instead.

See [docs/architecture.md](docs/architecture.md) for the design choices behind each stage.

## Evaluation

The benchmark in `examples/questions.json` holds eight questions over the four sample papers, each with a known source document and the keywords a correct answer needs. Reproduce with:

```bash
paperqa evaluate --papers examples/papers --questions examples/questions.json
```

Measured on this benchmark (top_k = 5, offline TF-IDF backend):

| Metric | Score |
| --- | --- |
| Hit rate@5 | 1.000 |
| MRR | 1.000 |
| Context precision | 0.925 |
| Context recall | 1.000 |

Hit rate and MRR measure whether the expected source document is retrieved and how highly it ranks; context precision measures how much of the retrieved context comes from the expected source; context recall measures whether the retrieved context covers the answer keywords.

## Project Structure

```text
PaperQA_RAG/
├── app.py                  FastAPI service (/health, /index, /ask)
├── pyproject.toml
├── requirements.txt
├── src/paperqa_rag/
│   ├── config.py           Settings dataclass
│   ├── ingestion.py        Text, Markdown and PDF loading
│   ├── chunking.py         Sentence-aware chunking
│   ├── embeddings.py       Transformer and TF-IDF embedders
│   ├── store.py            NumPy vector store with disk persistence
│   ├── retrieval.py        BM25, dense and hybrid (RRF) retrieval
│   ├── reranking.py        Cross-encoder and lexical rerankers
│   ├── generation.py       Citation-grounded answer composition
│   ├── pipeline.py         End-to-end pipeline
│   ├── evaluation.py       Benchmark metrics
│   └── cli.py              paperqa command-line interface
├── examples/
│   ├── papers/             Four sample papers (Markdown)
│   └── questions.json      Eight-question benchmark
├── tests/                  Pytest suite (runs offline)
└── docs/architecture.md    Design notes
```

## Citation

If you use this software in your research, please cite it using `CITATION.cff`, or with the following BibTeX entry:

```bibtex
@software{paperqa_rag,
  author  = {Ul Haq, Rizwan},
  title   = {PaperQA_RAG: Intelligent Document Retrieval and Question Answering},
  version = {0.1.0},
  license = {MIT}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
