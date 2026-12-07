"""Immutable evidence snapshots and point-in-time retrieval."""

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from struct import pack, unpack
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

from rag import EMBED_MODEL, OLLAMA, Index, ModelError, model_ids, vectorize

SCHEMA_VERSION = 1
SAFE_METHODS = ("temporal_keyword", "temporal_rrf", "temporal_faceted")
METHODS = ("dense", "rrf", "scoped_rrf", *SAFE_METHODS)
FACETS = {
    "observation": "observed failure execution log symptom error outcome",
    "diagnosis": "confirmed cause investigation why underlying explanation",
    "check": "first diagnostic step what to check verify inspect",
    "recovery": "approved recovery remediation resume rerun conditions",
}


@dataclass(frozen=True)
class Evidence:
    id: str
    family: str
    revision: int
    job: str
    environment: str
    incident: str | None
    facet: str
    effective_from: str
    effective_until: str | None
    published_on: str
    authority: str
    heading: str
    text: str

    @property
    def searchable(self):
        return f"{self.job} {self.heading} {self.text}"

    def citation(self):
        return {**asdict(self), "sha256": sha256(self.text.encode()).hexdigest()}


def iso_date(value):
    day = date.fromisoformat(value)
    if value != day.isoformat():
        raise ValueError("Use ISO dates in YYYY-MM-DD format.")
    return day


@dataclass(frozen=True)
class Query:
    job: str
    environment: str
    incident: str
    event_date: str
    as_of: str
    question: str
    facets: tuple[str, ...]

    def __post_init__(self):
        if iso_date(self.event_date) > iso_date(self.as_of):
            raise ValueError("The event date must be on or before the as-of date.")
        if not all(isinstance(text, str) and text.strip()
                   for text in (self.job, self.environment, self.incident, self.question)):
            raise ValueError("The job, environment, incident, and question are required.")
        if not 1 <= len(self.facets) <= 3 or len(set(self.facets)) != len(self.facets) or any(
            facet not in FACETS for facet in self.facets
        ):
            raise ValueError("Choose one to three distinct evidence types.")


def embedding_digest():
    try:
        with urlopen(OLLAMA + "/api/tags", timeout=10) as response:
            payload = json.load(response)
        for model in payload["models"]:
            if model.get("name") == EMBED_MODEL and model.get("digest"):
                return model["digest"]
    except (URLError, TimeoutError, KeyError, ValueError) as exc:
        raise ModelError("Could not read the embedding model digest from local Ollama.") from exc
    raise ModelError(f"Install {EMBED_MODEL} in Ollama before using embeddings.")


def embed_batch(texts, *, query=False, size=32):
    return [vector for start in range(0, len(texts), size)
            for vector in vectorize(texts[start:start + size], query=query)]


def prepare_store(path, documents, corpus_hash, *, embeddings):
    path = path.resolve()
    if path.exists():
        raise ValueError(f"Index already exists at {path}. Choose a new database path to rebuild.")
    if not documents or len({doc.id for doc in documents}) != len(documents):
        raise ValueError("The corpus must contain unique evidence IDs.")
    digest = embedding_digest() if embeddings else None
    vectors = embed_batch([doc.searchable for doc in documents]) if embeddings else [None] * len(documents)
    if embeddings and embedding_digest() != digest:
        raise ModelError("The local embedding model changed during index construction.")
    width = len(vectors[0]) if embeddings else 0
    if embeddings and any(len(vector) != width for vector in vectors):
        raise ModelError("Embedding size changed during index construction.")
    metadata = {
        "schema": SCHEMA_VERSION, "corpus_sha256": corpus_hash, "documents": len(documents),
        "embedding_model": EMBED_MODEL if embeddings else None,
        "embedding_digest": digest, "embedding_width": width,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "index.sqlite"
        with closing(sqlite3.connect(temporary)) as connection, connection:
            connection.execute("CREATE TABLE manifest (data TEXT NOT NULL)")
            connection.execute(
                "CREATE TABLE evidence (id TEXT PRIMARY KEY, data TEXT NOT NULL, embedding BLOB)"
            )
            connection.execute("INSERT INTO manifest VALUES (?)", (json.dumps(metadata),))
            connection.executemany("INSERT INTO evidence VALUES (?, ?, ?)", (
                (doc.id, json.dumps(asdict(doc), sort_keys=True),
                 pack(f"<{width}f", *vector) if vector is not None else None)
                for doc, vector in zip(documents, vectors, strict=True)
            ))
        path.hardlink_to(temporary)
    return metadata


def open_store(path, *, expected_hash=None):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        metadata = json.loads(conn.execute("SELECT data FROM manifest").fetchone()[0])
        if metadata["schema"] != SCHEMA_VERSION:
            raise ValueError("Unsupported index schema. Rebuild into a new database.")
        if expected_hash and expected_hash != metadata["corpus_sha256"]:
            raise ValueError("The benchmark corpus differs from this index. Build a new snapshot.")
        records = conn.execute("SELECT id, data, embedding FROM evidence ORDER BY id").fetchall()
    if len(records) != metadata["documents"]:
        raise ValueError("The index document count does not match its manifest.")
    index = Index([Evidence(**json.loads(raw)) for _, raw, _ in records])
    if metadata["embedding_width"]:
        index.vectors = {
            pid: unpack(f"<{metadata['embedding_width']}f", vector) for pid, _, vector in records
        }
    return index, metadata


def verify_model(metadata):
    if metadata["embedding_width"] and (
        metadata["embedding_model"] != EMBED_MODEL or metadata["embedding_digest"] != embedding_digest()
    ):
        raise ModelError("The active embedding model differs from the indexed model. Rebuild the index.")


def classify_evidence(documents, query):
    """Return eligible evidence IDs and exclusion reasons relative to a query's two dates."""
    excluded = {}
    candidates = {}
    for doc in documents:
        if doc.job != query.job:
            excluded[doc.id] = "different_job"
        elif doc.environment != query.environment:
            excluded[doc.id] = "different_environment"
        elif doc.incident is not None and doc.incident != query.incident:
            excluded[doc.id] = "different_incident"
        elif doc.published_on > query.as_of:
            excluded[doc.id] = "not_yet_published"
        elif doc.effective_from > query.event_date or (
            doc.effective_until and doc.effective_until <= query.event_date
        ):
            excluded[doc.id] = "outside_effective_window"
        else:
            candidates.setdefault(doc.family, []).append(doc)
    eligible = set()
    for revisions in candidates.values():
        chosen = max(revisions, key=lambda doc: (doc.published_on, doc.revision, doc.id))
        for doc in revisions:
            if doc.id != chosen.id:
                excluded[doc.id] = "superseded_revision"
            elif doc.authority != "confirmed":
                excluded[doc.id] = "provisional_evidence"
            else:
                eligible.add(doc.id)
    return eligible, excluded


def facet_query(query, facet):
    return f"{query.question} {FACETS[facet]}"


def retrieve(index, query, method, *, vectors=None, top_k=3):
    if method not in METHODS or not len(query.facets) <= top_k <= 10:
        raise ValueError("Choose a known method and a cutoff from the number of facets to ten.")
    docs = index.passages.values()
    eligible, excluded = classify_evidence(docs, query)
    if method in SAFE_METHODS:
        candidates = eligible
    elif method == "scoped_rrf":
        candidates = {doc.id for doc in docs if doc.job == query.job
                      and doc.environment == query.environment
                      and (doc.incident is None or doc.incident == query.incident)}
    else:
        candidates = {doc.id for doc in docs if doc.job == query.job}
    algorithm = {"dense": "semantic", "temporal_keyword": "keyword"}.get(method, "hybrid")
    precomputed = vectors or {}

    def search(text, ids, cutoff):
        if not ids:
            return []
        return index.search(text, method=algorithm, top_k=cutoff, candidate_ids=ids,
                            query_vector=precomputed.get(text))

    ranked = search(query.question, candidates, top_k)
    if method == "temporal_faceted":
        allocated = []
        for facet in query.facets:
            pool = {pid for pid in candidates if index.passages[pid].facet == facet}
            allocated.extend(search(facet_query(query, facet), pool, 1))
        used = {doc.id for doc, _ in allocated}
        ranked = (allocated + [(doc, score) for doc, score in ranked if doc.id not in used])[:top_k]
    return ranked, excluded, len(candidates)


def respond(index, query, method, *, use_model=False, vectors=None, top_k=3):
    ranked, excluded, candidate_count = retrieve(index, query, method, vectors=vectors, top_k=top_k)
    if method in SAFE_METHODS and any(doc.id in excluded for doc, _ in ranked):
        raise RuntimeError("An ineligible passage reached a point-in-time answer.")
    pools = {facet: [doc for doc, _ in ranked if doc.facet == facet] for facet in query.facets}
    first = {facet: docs[0].id for facet, docs in pools.items() if docs}
    selected, mode = first, "extractive"
    if use_model and first:
        try:
            selected = model_ids(query.question, {facet: pools[facet] for facet in first})
            mode = "model_selected"
        except ModelError:
            mode = "extractive_fallback"
    citations = {facet: index.passages[pid].citation() for facet, pid in selected.items() if pid}
    missing = [facet for facet in query.facets if facet not in citations]
    status = "insufficient_evidence" if not citations else "partial" if missing else "answered"
    return {
        "status": status, "mode": mode, "citations": citations, "missing": missing,
        "retrieved": [{"id": doc.id, "facet": doc.facet, "score": score,
                       "excluded_reason": excluded.get(doc.id)} for doc, score in ranked],
        "audit": {"candidate_count": candidate_count, "excluded": dict(Counter(excluded.values()))},
    }
