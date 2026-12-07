"""Run a terminal or browser demo of Pipeline Triage Copilot."""

import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from rag import LABELS, METHODS, ROOT, Index, ModelError, answer, load_corpus


def response_json(result):
    return {
        **result,
        "missing": [LABELS[facet] for facet in result["missing"]],
        "evidence": [{**entry, "passage": asdict(entry["passage"])} for entry in result["evidence"]],
        "passages": [{"passage": asdict(p), "score": score} for p, score in result["passages"]],
    }


def question_value(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 600:
        raise ValueError("Enter a question between 1 and 600 characters.")
    return value.strip()


def serve(index, *, port, use_model):
    page = (ROOT / "web.html").read_bytes()
    methods = METHODS if index.vectors else ("keyword",)

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, content, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, code, payload):
            self.send(code, json.dumps(payload).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path == "/config":
                self.send_json(200, {"methods": methods, "model": use_model})
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            if self.path != "/ask":
                self.send_json(404, {"error": "Page not found."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 4096:
                    raise ValueError("Send a JSON question up to 4 KB.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Send a JSON object.")
                question = question_value(payload.get("question"))
                method = payload.get("method", "keyword")
                if method not in methods:
                    raise ValueError("Choose an available retrieval method.")
            except (ValueError, UnicodeError) as exc:
                self.send_json(400, {"error": str(exc)})
                return
            try:
                result = answer(index, question, method=method, use_model=use_model)
            except ModelError as exc:
                self.send_json(503, {"error": str(exc)})
                return
            self.send_json(200, response_json(result))

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--method", choices=METHODS, default="keyword")
    ask.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    ask.add_argument("--model", action="store_true")
    ask.add_argument("--json", action="store_true")
    web = commands.add_parser("serve")
    web.add_argument("--port", type=int, default=8784)
    web.add_argument("--embeddings", action="store_true")
    web.add_argument("--model", action="store_true")
    args = parser.parse_args()
    embeddings = args.embeddings if args.command == "serve" else args.method != "keyword"
    try:
        index = Index(load_corpus(args.corpus), embeddings=embeddings)
        if args.command == "serve":
            serve(index, port=args.port, use_model=args.model)
            return
        result = response_json(answer(index, question_value(args.question), method=args.method,
                                      top_k=args.top_k, use_model=args.model))
    except (ModelError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"{result['status'].replace('_', ' ').title()} · {result['mode']}")
    for entry in result["evidence"]:
        p = entry["passage"]
        print(f"\n{entry['label']}\n{p['text']}\n[{p['id']}] {p['path']}:{p['line']}")
    if result["message"]:
        print(f"\n{result['message']}")
    if result["missing"]:
        print("Missing: " + ", ".join(result["missing"]))
    if result["passages"]:
        print("\nRetrieved: " + ", ".join(item["passage"]["id"] for item in result["passages"]))


if __name__ == "__main__":
    main()
