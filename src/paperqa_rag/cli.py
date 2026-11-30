"""Command-line interface.

Usage:
    paperqa index <directory> [--index-dir DIR]
    paperqa ask "question" [--index-dir DIR] [--top-k K]
    paperqa evaluate [--papers DIR] [--questions FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .evaluation import evaluate
from .pipeline import PaperQAPipeline


def _print_answer(answer) -> None:
    print(f"Question: {answer.question}\n")
    print(f"Answer: {answer.text}\n")
    if answer.citations:
        print("Sources:")
        for number, citation in enumerate(answer.citations, start=1):
            print(f"  [{number}] {citation.source}, page {citation.page}")
            print("      > " + citation.excerpt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="paperqa",
        description="Intelligent document retrieval and question answering.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index a directory of documents")
    p_index.add_argument("directory")
    p_index.add_argument("--index-dir", default=None)

    p_ask = sub.add_parser("ask", help="Ask a question over the index")
    p_ask.add_argument("question")
    p_ask.add_argument("--index-dir", default=None)
    p_ask.add_argument("--top-k", type=int, default=None)

    p_eval = sub.add_parser("evaluate", help="Run the benchmark evaluation")
    p_eval.add_argument("--papers", default="examples/papers")
    p_eval.add_argument("--questions", default="examples/questions.json")
    p_eval.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if getattr(args, "index_dir", None):
        settings.index_dir = Path(args.index_dir)
    pipeline = PaperQAPipeline(settings)

    if args.command == "index":
        count = pipeline.index_documents([args.directory])
        target = pipeline.save_index()
        print(f"Indexed {count} chunks from {args.directory} -> {target}")
        return 0

    if args.command == "ask":
        pipeline.load_index()
        answer = pipeline.ask(args.question, top_k=args.top_k)
        _print_answer(answer)
        return 0

    if args.command == "evaluate":
        pipeline.index_documents([args.papers])
        benchmark = json.loads(Path(args.questions).read_text(encoding="utf-8"))
        results = evaluate(pipeline, benchmark, top_k=args.top_k)
        summary = {k: v for k, v in results.items() if k != "per_question"}
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
