from paperqa_rag.chunking import SentenceChunker, split_sentences
from paperqa_rag.ingestion import Document


def _document(text: str) -> Document:
    return Document(source="paper.md", title="Paper", page=2, text=text)


def test_split_sentences_boundaries():
    text = "First sentence here. Second one follows! Is this third? Yes it is."
    sentences = split_sentences(text)
    assert len(sentences) == 4
    assert sentences[0] == "First sentence here."
    assert sentences[-1] == "Yes it is."


def test_chunks_respect_budget_and_carry_provenance():
    text = " ".join(
        f"Sentence number {i} discusses gastric lesions and endoscopy findings."
        for i in range(30)
    )
    chunker = SentenceChunker(chunk_size=300, overlap=60)
    chunks = chunker.chunk_document(_document(text))
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 300
        assert chunk.source == "paper.md"
        assert chunk.page == 2
        assert chunk.chunk_id.startswith("paper.md#p2-")


def test_chunks_do_not_cut_sentences():
    text = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota. Kappa lambda mu."
    chunker = SentenceChunker(chunk_size=40, overlap=10)
    chunks = chunker.chunk_document(_document(text))
    for chunk in chunks:
        assert chunk.text.endswith(".")


def test_overlap_repeats_trailing_sentence():
    text = " ".join(f"Finding {i} was recorded in the study cohort." for i in range(12))
    chunker = SentenceChunker(chunk_size=200, overlap=80)
    chunks = chunker.chunk_document(_document(text))
    assert len(chunks) >= 2
    first_sentences = chunks[0].text.split(". ")
    second_sentences = chunks[1].text.split(". ")
    assert first_sentences[-1].strip(" .") in chunks[1].text
    assert second_sentences[0] != ""


def test_single_long_sentence_stands_alone():
    long_sentence = "word " * 200 + "end."
    chunker = SentenceChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk_document(_document(long_sentence.strip()))
    assert len(chunks) == 1
    assert chunks[0].text.startswith("word")
