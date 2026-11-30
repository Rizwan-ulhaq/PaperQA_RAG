import pytest

from paperqa_rag.pipeline import PaperQAPipeline


@pytest.fixture(scope="module")
def pipeline(papers_dir) -> PaperQAPipeline:
    pipe = PaperQAPipeline()
    pipe.index_documents([papers_dir])
    return pipe


def test_index_covers_all_fixtures(pipeline):
    sources = {chunk.source for chunk in pipeline.store.chunks}
    assert sources == {
        "transformers_attention.md",
        "convolutional_networks.md",
        "recurrent_networks.md",
    }
    assert len(pipeline.store) >= 3


def test_ask_returns_citation_grounded_answer(pipeline):
    answer = pipeline.ask(
        "How does self-attention capture dependencies between positions "
        "in a sequence?"
    )
    assert answer.text
    assert "No relevant passages" not in answer.text
    assert answer.citations
    assert any(
        citation.source == "transformers_attention.md"
        for citation in answer.citations
    )
    for citation in answer.citations:
        assert citation.chunk_id.startswith(citation.source)
        assert citation.excerpt


def test_ask_other_domain(pipeline):
    answer = pipeline.ask(
        "Which network processes a sequence one element at a time using "
        "a hidden state?"
    )
    assert answer.citations
    assert any(
        citation.source == "recurrent_networks.md"
        for citation in answer.citations
    )
