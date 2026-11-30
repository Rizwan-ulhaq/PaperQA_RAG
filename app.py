"""FastAPI service for PaperQA_RAG.

Run with:  uvicorn app:app --reload

Endpoints:
    GET  /health   service status and index size
    POST /index    {"directory": "examples/papers"}
    POST /ask      {"question": "...", "top_k": 5}
"""

from __future__ import annotations

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised only without deps
    raise ImportError(
        "app.py requires FastAPI. Install it with: pip install fastapi uvicorn"
    ) from exc

from paperqa_rag.config import Settings
from paperqa_rag.pipeline import PaperQAPipeline

app = FastAPI(title="PaperQA_RAG", version="0.1.0")
pipeline = PaperQAPipeline(Settings.from_env())


class IndexRequest(BaseModel):
    directory: str


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": len(pipeline.store)}


@app.post("/index")
def index(request: IndexRequest) -> dict:
    try:
        count = pipeline.index_documents([request.directory])
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    pipeline.save_index()
    return {"indexed_chunks": count, "directory": request.directory}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    if len(pipeline.store) == 0:
        raise HTTPException(
            status_code=409, detail="No index yet. POST /index first."
        )
    answer = pipeline.ask(request.question, top_k=request.top_k)
    return {
        "question": answer.question,
        "answer": answer.text,
        "citations": [
            {
                "source": citation.source,
                "page": citation.page,
                "chunk_id": citation.chunk_id,
                "excerpt": citation.excerpt,
            }
            for citation in answer.citations
        ],
    }
