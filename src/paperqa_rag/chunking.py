"""Sentence-aware chunking.

Chunks are packed from whole sentences up to a target character budget, so a
chunk never cuts a sentence in half. Sentence boundaries come from the spaCy
sentencizer when spaCy is installed, with a regular-expression splitter as
the fallback. A trailing overlap of whole sentences is carried into the next
chunk to preserve local context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ingestion import Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")


@dataclass
class Chunk:
    """A retrievable unit of text with full provenance."""

    chunk_id: str
    source: str
    title: str
    page: int
    text: str
    metadata: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy when available.

    Markdown headings are kept as standalone segments so they never merge
    with the paragraph that follows them.
    """
    sentences: list[str] = []
    buffer: list[str] = []

    def flush_buffer() -> None:
        if not buffer:
            return
        joined = re.sub(r"\s+", " ", " ".join(buffer)).strip()
        buffer.clear()
        if not joined:
            return
        spacy_sentences = _split_with_spacy(joined)
        if spacy_sentences is not None:
            sentences.extend(spacy_sentences)
            return
        parts = _SENTENCE_END.split(joined)
        sentences.extend(part.strip() for part in parts if part.strip())

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            flush_buffer()
            heading = stripped.lstrip("#").strip()
            if heading:
                sentences.append(heading)
        elif stripped:
            buffer.append(stripped)
        else:
            flush_buffer()
    flush_buffer()
    return sentences


def _split_with_spacy(text: str) -> list[str] | None:
    try:
        import spacy
    except ImportError:
        return None
    try:
        nlp = spacy.blank("en")
    except Exception:
        return None
    nlp.add_pipe("sentencizer")
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


class SentenceChunker:
    """Pack sentences into chunks of at most ``chunk_size`` characters."""

    def __init__(self, chunk_size: int = 900, overlap: int = 120):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        sentences = split_sentences(document.text)
        chunks: list[Chunk] = []
        current: list[str] = []
        current_len = 0
        carried = 0  # leading sentences in `current` repeated from before

        def flush() -> None:
            nonlocal current, current_len, carried
            if not current:
                return
            if len(current) == carried and chunks:
                # Only repeated overlap remains; emitting it would create a
                # duplicate chunk with no new content.
                current, current_len, carried = [], 0, 0
                return
            text = " ".join(current)
            index = len(chunks)
            metadata = dict(document.metadata)
            metadata["sentences"] = list(current)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.source}#p{document.page}-{index}",
                    source=document.source,
                    title=document.title,
                    page=document.page,
                    text=text,
                    metadata=metadata,
                )
            )
            # Keep trailing sentences as overlap for the next chunk.
            kept: list[str] = []
            kept_len = 0
            for sentence in reversed(current):
                if kept_len + len(sentence) > self.overlap:
                    break
                kept.insert(0, sentence)
                kept_len += len(sentence) + 1
            current = kept
            current_len = kept_len
            carried = len(kept)

        for sentence in sentences:
            if current and current_len + len(sentence) + 1 > self.chunk_size:
                flush()
            # A single sentence longer than the budget stands alone.
            current.append(sentence)
            current_len += len(sentence) + 1
        flush()
        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(self.chunk_document(document))
        return chunks
