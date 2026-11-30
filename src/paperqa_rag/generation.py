"""Answer composition with citation grounding.

The default composer is extractive: it ranks the sentences of the retrieved
chunks against the question and builds the answer from the strongest
sentences, each carrying a citation to its source chunk. The answer is
therefore fully traceable and the pipeline works offline. When an
``OPENAI_API_KEY`` is configured and the ``openai`` package is installed, an
LLM can instead phrase the answer from the same retrieved evidence; the
citations still come from the retrieval stage.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

from .chunking import Chunk, split_sentences

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "is",
    "are", "was", "were", "what", "which", "how", "does", "do", "did",
    "with", "using", "use", "used", "by", "from", "that", "this", "it",
    "as", "at", "be", "been", "were", "than", "then",
}


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Citation:
    """A pointer from an answer sentence to its source passage."""

    source: str
    page: int
    chunk_id: str
    excerpt: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)


class AnswerComposer:
    """Build citation-grounded answers from retrieved chunks."""

    def __init__(self, max_sentences: int = 5):
        self.max_sentences = max_sentences

    def compose(self, question: str, chunks: list[Chunk]) -> Answer:
        if not chunks:
            return Answer(
                question=question,
                text="No relevant passages were found in the indexed documents.",
                citations=[],
                chunks=[],
            )
        if os.environ.get("OPENAI_API_KEY"):
            llm_answer = self._compose_with_llm(question, chunks)
            if llm_answer is not None:
                return llm_answer
        return self._compose_extractive(question, chunks)

    def _compose_extractive(self, question: str, chunks: list[Chunk]) -> Answer:
        query_terms = set(_content_tokens(question))
        # Sentence candidates across all retrieved chunks.
        candidates: list[tuple[float, int, str, Chunk]] = []
        doc_freq: Counter = Counter()
        per_chunk_sentences: list[tuple[Chunk, list[str]]] = []
        for chunk in chunks:
            # Chunks built by SentenceChunker carry their exact sentence
            # boundaries; re-splitting joined text would lose them.
            sentences = chunk.metadata.get("sentences") or split_sentences(chunk.text)
            per_chunk_sentences.append((chunk, sentences))
            seen: set[str] = set()
            for sentence in sentences:
                for term in set(_content_tokens(sentence)):
                    if term not in seen:
                        doc_freq[term] += 1
                        seen.add(term)
        total_docs = max(len(chunks), 1)
        for position, (chunk, sentences) in enumerate(per_chunk_sentences):
            for sentence in sentences:
                terms = _content_tokens(sentence)
                if not terms:
                    continue
                score = 0.0
                for term in terms:
                    if term in query_terms:
                        idf = math.log(1 + (total_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                        score += idf
                # Earlier (higher-ranked) chunks get a mild prior.
                score *= 1.0 + 0.1 * (len(chunks) - position) / len(chunks)
                if score > 0:
                    candidates.append((score, position, sentence, chunk))
        candidates.sort(key=lambda item: -item[0])
        # Prefer complete statements over headings and fragments.
        complete = [c for c in candidates if c[2].rstrip().endswith((".", "!", "?"))]
        if complete:
            candidates = complete

        selected: list[tuple[int, str, Chunk]] = []
        used_chunks: set[str] = set()
        for _score, position, sentence, chunk in candidates:
            if len(selected) >= self.max_sentences:
                break
            if any(sentence == existing for _p, existing, _c in selected):
                continue
            selected.append((position, sentence, chunk))
            used_chunks.add(chunk.chunk_id)
        if not selected:  # question terms matched nothing; use lead sentences
            for position, (chunk, sentences) in enumerate(per_chunk_sentences[:2]):
                if sentences:
                    selected.append((position, sentences[0], chunk))
                    used_chunks.add(chunk.chunk_id)

        selected.sort(key=lambda item: item[0])
        lines: list[str] = []
        citations: list[Citation] = []
        for number, (_position, sentence, chunk) in enumerate(selected, start=1):
            lines.append(f"{sentence} [{number}]")
            citations.append(
                Citation(
                    source=chunk.source,
                    page=chunk.page,
                    chunk_id=chunk.chunk_id,
                    excerpt=sentence[:200],
                )
            )
        return Answer(
            question=question,
            text=" ".join(lines),
            citations=citations,
            chunks=chunks,
        )

    def _compose_with_llm(self, question: str, chunks: list[Chunk]) -> Answer | None:
        try:
            from openai import OpenAI
        except ImportError:
            return None
        try:
            context = "\n\n".join(
                f"[{i}] ({chunk.source}, page {chunk.page}) {chunk.text}"
                for i, chunk in enumerate(chunks, start=1)
            )
            client = OpenAI()
            response = client.chat.completions.create(
                model=os.environ.get("PAPERQA_LLM_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer the question using only the provided "
                            "passages. Cite passages inline as [n]."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Passages:\n{context}\n\nQuestion: {question}",
                    },
                ],
            )
            text = response.choices[0].message.content or ""
        except Exception:
            return None
        citations = [
            Citation(
                source=chunk.source,
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                excerpt=chunk.text[:200],
            )
            for chunk in chunks
        ]
        return Answer(question=question, text=text, citations=citations, chunks=chunks)
