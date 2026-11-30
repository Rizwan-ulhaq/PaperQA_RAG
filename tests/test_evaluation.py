import json
from pathlib import Path

from paperqa_rag.evaluation import evaluate
from paperqa_rag.pipeline import PaperQAPipeline

ROOT = Path(__file__).parent.parent


def test_evaluation_metrics_are_valid():
    pipeline = PaperQAPipeline()
    pipeline.index_documents([ROOT / "examples" / "papers"])
    benchmark = json.loads(
        (ROOT / "examples" / "questions.json").read_text(encoding="utf-8")
    )
    results = evaluate(pipeline, benchmark, top_k=5)
    assert results["questions"] == len(benchmark) == 8
    for metric in ("hit_rate", "mrr", "context_precision", "context_recall"):
        assert 0.0 <= results[metric] <= 1.0, metric
    assert results["hit_rate"] > 0
    assert len(results["per_question"]) == 8
