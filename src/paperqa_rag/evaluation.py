"""Benchmark evaluation for retrieval and answer quality.

Each benchmark item names the document a question should be answered from
and the keywords a good answer should contain. From the pipeline's retrieved
chunks and composed answer we compute:

- hit_rate@k: fraction of questions whose expected source appears in the
  top-k retrieved chunks
- MRR: mean reciprocal rank of the first chunk from the expected source
- context_precision: fraction of retrieved chunks that come from the
  expected source
- context_recall: fraction of answer keywords covered by the retrieved
  context (whether the evidence needed was actually retrieved)
"""

from __future__ import annotations

from .pipeline import PaperQAPipeline


def evaluate(pipeline: PaperQAPipeline, benchmark: list[dict], top_k: int = 5) -> dict:
    """Run a benchmark against a pipeline and return aggregate metrics."""
    if not benchmark:
        raise ValueError("Benchmark is empty.")

    hits = 0
    reciprocal_ranks: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    per_question: list[dict] = []

    for item in benchmark:
        question = item["question"]
        expected_source = item["expected_source"]
        keywords = [kw.lower() for kw in item.get("answer_keywords", [])]

        indices = pipeline.retrieve(question, top_k=top_k)
        retrieved = [pipeline.store.chunks[i] for i in indices]
        sources = [chunk.source for chunk in retrieved]

        rank = next(
            (pos for pos, src in enumerate(sources, start=1) if src == expected_source),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        relevant = sum(1 for src in sources if src == expected_source)
        precision = relevant / len(sources) if sources else 0.0
        precisions.append(precision)

        context_text = " ".join(chunk.text.lower() for chunk in retrieved)
        if keywords:
            covered = sum(1 for kw in keywords if kw in context_text)
            recall = covered / len(keywords)
        else:
            recall = 1.0
        recalls.append(recall)

        per_question.append(
            {
                "question": question,
                "expected_source": expected_source,
                "first_relevant_rank": rank,
                "context_precision": round(precision, 4),
                "context_recall": round(recall, 4),
            }
        )

    n = len(benchmark)
    return {
        "questions": n,
        "top_k": top_k,
        "hit_rate": round(hits / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "context_precision": round(sum(precisions) / n, 4),
        "context_recall": round(sum(recalls) / n, 4),
        "per_question": per_question,
    }
