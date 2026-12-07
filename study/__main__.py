"""Index, query, and evaluate the point-in-time RAG pipeline."""

import argparse
import json
from pathlib import Path
import sqlite3

from rag import ModelError

from .evaluation import run_study
from .fixture import fixture
from .retrieval import FACETS, SAFE_METHODS, Query, open_store, prepare_store, respond, verify_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".study/evidence.sqlite"))
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index", help="Build an immutable SQLite evidence snapshot")
    build.add_argument("--embeddings", action="store_true", help="Index local Ollama embeddings")
    ask = commands.add_parser("ask", help="Retrieve and cite evidence with an explicit time cutoff")
    ask.add_argument("question")
    ask.add_argument("--job", required=True)
    ask.add_argument("--incident", required=True)
    ask.add_argument("--environment", choices=("production", "lab"), default="production")
    ask.add_argument("--event", required=True, help="Date of the investigated run")
    ask.add_argument("--as-of", required=True, help="Latest date on which evidence could be known")
    ask.add_argument("--need", choices=FACETS, action="append", required=True)
    ask.add_argument("--method", choices=SAFE_METHODS)
    ask.add_argument("--model", action="store_true", help="Use optional local Qwen evidence selection")
    browser = commands.add_parser("serve", help="Compare a before and after snapshot in a browser")
    browser.add_argument("--port", type=int, default=8785)
    evaluate = commands.add_parser("evaluate", help="Run one frozen split")
    evaluate.add_argument("--split", choices=("dev", "test"), required=True)
    evaluate.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "index":
            docs, _, corpus_hash, _ = fixture()
            metadata = prepare_store(args.db, docs, corpus_hash, embeddings=args.embeddings)
            print(json.dumps({"database": str(args.db), **metadata}, indent=2))
        elif args.command == "ask":
            index, metadata = open_store(args.db)
            query = Query(args.job, args.environment, args.incident, args.event, args.as_of,
                          args.question, tuple(args.need))
            method = args.method or ("temporal_faceted" if index.vectors else "temporal_keyword")
            if method != "temporal_keyword":
                verify_model(metadata)
            print(json.dumps(respond(index, query, method, use_model=args.model), indent=2))
        elif args.command == "serve":
            from .demo import serve
            index, metadata = open_store(args.db)
            verify_model(metadata)
            serve(index, port=args.port)
        else:
            _, cases, corpus_hash, fixture_hash = fixture()
            index, metadata = open_store(args.db, expected_hash=corpus_hash)
            verify_model(metadata)
            report = run_study(index, metadata, cases, split=args.split, fixture_hash=fixture_hash)
            if args.output:
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            summary = {method: value["overall"] for method, value in report["methods"].items()}
            print(json.dumps(summary, indent=2))
    except (ValueError, OSError, sqlite3.Error, ModelError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
