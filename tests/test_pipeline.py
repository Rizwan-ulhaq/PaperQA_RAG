from pathlib import Path

import pytest

from paperqa_rag.pipeline import PaperQAPipeline

PAPERS = Path(__file__).parent.parent / "examples" / "papers"


@pytest.fixture(scope="module")
def pipeline() -> PaperQAPipeline:
    pipe = PaperQAPipeline()
    pipe.index_documents([PAPERS])
    return pipe


def test_index_covers_all_papers(pipeline):
    sources = {chunk.source for chunk in pipeline.store.chunks}
    assert sources == {
        "gastric_cancer_endoscopy.md",
        "alzheimers_mri_cnn_lstm.md",
        "brain_tumor_cnn_transformer.md",
        "bone_fracture_xray_cnn.md",
    }
    assert len(pipeline.store) >= 8


def test_ask_returns_citation_grounded_answer(pipeline):
    answer = pipeline.ask(
        "What accuracy did the hybrid cascaded framework achieve for "
        "gastric cancer classification?"
    )
    assert answer.text
    assert "No relevant passages" not in answer.text
    assert answer.citations
    assert any(
        citation.source == "gastric_cancer_endoscopy.md"
        for citation in answer.citations
    )
    for citation in answer.citations:
        assert citation.chunk_id.startswith(citation.source)
        assert citation.excerpt


def test_ask_other_domain(pipeline):
    answer = pipeline.ask("Which bone fracture system used DenseNet-121?")
    assert answer.citations
    assert any(
        citation.source == "bone_fracture_xray_cnn.md"
        for citation in answer.citations
    )
