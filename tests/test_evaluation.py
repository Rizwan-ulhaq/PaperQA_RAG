from paperqa_rag.evaluation import evaluate
from paperqa_rag.pipeline import PaperQAPipeline

BENCHMARK = [
    {
        "question": (
            "What mechanism lets each position attend to every other "
            "position in a sequence?"
        ),
        "expected_source": "transformers_attention.md",
        "answer_keywords": ["self-attention", "attend"],
    },
    {
        "question": "Which layers reduce spatial resolution in a convolutional network?",
        "expected_source": "convolutional_networks.md",
        "answer_keywords": ["pooling", "spatial resolution"],
    },
    {
        "question": (
            "What carries information from earlier elements forward in a "
            "recurrent network?"
        ),
        "expected_source": "recurrent_networks.md",
        "answer_keywords": ["hidden state", "earlier"],
    },
]


def test_evaluation_metrics_are_valid(papers_dir):
    pipeline = PaperQAPipeline()
    pipeline.index_documents([papers_dir])
    results = evaluate(pipeline, BENCHMARK, top_k=5)
    assert results["questions"] == len(BENCHMARK) == 3
    for metric in ("hit_rate", "mrr", "context_precision", "context_recall"):
        assert 0.0 <= results[metric] <= 1.0, metric
    assert results["hit_rate"] > 0
    assert len(results["per_question"]) == 3
