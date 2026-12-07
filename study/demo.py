"""Serve a local comparison view over two snapshots of the same incident."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from rag import ModelError, vectorize

from .fixture import EVENT
from .retrieval import Query, facet_query, iso_date, respond


def compare(index, job, before, after):
    if job not in index.jobs:
        raise ValueError("Choose a job from the indexed study.")
    if iso_date(before) > iso_date(after):
        raise ValueError("The earlier answer date must precede the later answer date.")
    question = (f"What did the {job} execution record report, what cause was confirmed, "
                "and how does the incident runbook say to recover?")
    facets = ("observation", "diagnosis", "recovery")
    early = Query(job, "production", "jul-incident", EVENT, before, question, facets)
    late = Query(job, "production", "jul-incident", EVENT, after, question, facets)
    if index.vectors:
        method = "temporal_faceted"
        texts = [question, *(facet_query(early, facet) for facet in facets)]
        vectors = dict(zip(texts, vectorize(texts, query=True), strict=True))
    else:
        method, vectors = "temporal_keyword", {}
    return {
        "method": method, "question": question, "event": EVENT,
        "snapshots": [{"as_of": query.as_of, **respond(index, query, method, vectors=vectors)}
                      for query in (early, late)],
    }


def serve(index, *, port):
    page = Path(__file__).with_name("demo.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, payload):
            self.send(status, json.dumps(payload).encode())

        def do_GET(self):
            if self.path == "/":
                self.send(200, page, "text/html")
            elif self.path == "/config":
                self.send_json(200, {"jobs": index.jobs, "event": EVENT})
            else:
                self.send_json(404, {"error": "Route not found."})

        def do_POST(self):
            if self.path != "/compare":
                self.send_json(404, {"error": "Route not found."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 1024:
                    raise ValueError("Send a JSON comparison request up to 1 KB.")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("A comparison request must be a JSON object.")
                job, before, after = (body.get(key) for key in ("job", "before", "after"))
                if not all(isinstance(value, str) for value in (job, before, after)):
                    raise ValueError("Choose a job and two dates.")
                result = compare(index, job, before, after)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
            except ModelError as exc:
                self.send_json(503, {"error": str(exc)})
            else:
                self.send_json(200, result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
