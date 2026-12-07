"""Held-out retrieval and citation evaluation with paired job bootstrap."""

from collections import defaultdict
from dataclasses import asdict
from math import ceil, log2
from random import Random
from statistics import mean, median
from time import perf_counter_ns

from .retrieval import METHODS, embed_batch, facet_query, respond

TOP_K = 3
BOOTSTRAP_SEED = 731
BOOTSTRAP_REPLICATES = 4000


def evaluate_case(index, case, method, vectors):
    started = perf_counter_ns()
    result = respond(index, case["query"], method, vectors=vectors, top_k=TOP_K)
    microseconds = (perf_counter_ns() - started) / 1000
    ranks = result["retrieved"]
    known = set(case["required"])
    returned = {doc["id"] for doc in ranks}
    inadmissible = {doc["id"] for doc in ranks if doc["excluded_reason"]}
    cited = {doc["id"] for doc in result["citations"].values()}
    dcg = sum((doc["id"] in known) / log2(rank + 2) for rank, doc in enumerate(ranks))
    ideal = sum(1 / log2(rank + 2) for rank in range(min(TOP_K, len(known))))
    return {
        "id": case["id"], "job": case["query"].job, "slice": case["slice"],
        "query": asdict(case["query"]), "expected_status": case["status"],
        "gold": case["required"], "retrieved": ranks, "cited": sorted(cited),
        "status": result["status"], "missing": result["missing"], "audit": result["audit"],
        "recall": len(returned & known) / len(known) if known else None,
        "ndcg": dcg / ideal if ideal else None,
        "complete_retrieval": bool(known) and known <= returned,
        "exact_answer": cited == known and result["status"] == case["status"],
        "ineligible_hits": len(inadmissible),
        "ineligible_citations": len(cited & inadmissible),
        "rank_and_assemble_us": round(microseconds, 2),
    }


def aggregate(rows):
    evidence = [x for x in rows if x["gold"]]
    none = [x for x in rows if x["expected_status"] == "insufficient_evidence"]
    time = sorted(x["rank_and_assemble_us"] for x in rows)
    return {
        "cases": len(rows), "evidence_cases": len(evidence),
        "complete_retrieval": sum(x["complete_retrieval"] for x in evidence),
        "macro_recall_at_3": round(mean(x["recall"] for x in evidence), 4) if evidence else None,
        "ndcg_at_3": round(mean(x["ndcg"] for x in evidence), 4) if evidence else None,
        "exact_answers": sum(x["exact_answer"] for x in rows),
        "abstention_cases": len(none),
        "correct_abstentions": sum(x["exact_answer"] for x in none),
        "queries_with_ineligible_hits": sum(bool(x["ineligible_hits"]) for x in rows),
        "queries_with_ineligible_citations": sum(bool(x["ineligible_citations"]) for x in rows),
        "p50_rank_and_assemble_us": round(median(time), 2),
        "p95_rank_and_assemble_us": time[ceil(0.95 * len(time)) - 1],
    }


def paired_job_bootstrap(baseline, treatment, field):
    """Resample whole jobs so correlated time variants stay together."""
    reference = {row["id"]: row for row in baseline}
    if len(reference) != len(baseline) or set(reference) != {row["id"] for row in treatment}:
        raise ValueError("Paired runs must cover the same unique cases.")
    groups = defaultdict(list)
    for row in treatment:
        old = reference[row["id"]]
        if old[field] is not None and row[field] is not None:
            groups[row["job"]].append(float(row[field]) - float(old[field]))
    if not groups:
        return None
    clusters = [tuple(values) for _, values in sorted(groups.items())]
    rng = Random(BOOTSTRAP_SEED)
    draws = sorted(
        mean(value for group in rng.choices(clusters, k=len(clusters)) for value in group)
        for _ in range(BOOTSTRAP_REPLICATES)
    )
    low = ceil(0.025 * len(draws)) - 1
    high = ceil(0.975 * len(draws)) - 1
    return {
        "delta": round(mean(value for cluster in clusters for value in cluster), 4),
        "interval_95_percent": [round(draws[low], 4), round(draws[high], 4)],
        "job_clusters": len(clusters), "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
    }


def run_study(index, metadata, cases, *, split, fixture_hash):
    selected = [x for x in cases if x["split"] == split]
    if not selected:
        raise ValueError(f"No cases in {split!r}.")
    if index.vectors:
        queries = sorted({text for row in selected for text in (
            row["query"].question, *(facet_query(row["query"], facet) for facet in row["query"].facets)
        )})
        started = perf_counter_ns()
        vectors = dict(zip(queries, embed_batch(queries, query=True), strict=True))
        query_embedding_seconds = round((perf_counter_ns() - started) / 1e9, 3)
        methods = METHODS
    else:
        vectors, query_embedding_seconds, methods = {}, None, ("temporal_keyword",)
    results = {}
    for method in methods:
        rows = [evaluate_case(index, case, method, vectors) for case in selected]
        slices = {name: aggregate([x for x in rows if x["slice"] == name])
                  for name in sorted({x["slice"] for x in rows})}
        results[method] = {"overall": aggregate(rows), "slices": slices, "cases": rows}
    comparisons = {}
    for base, new in (("rrf", "scoped_rrf"), ("scoped_rrf", "temporal_rrf"),
                      ("temporal_rrf", "temporal_faceted")):
        if base in results and new in results:
            comparisons[f"{new}_vs_{base}"] = {
                field: paired_job_bootstrap(results[base]["cases"], results[new]["cases"], field)
                for field in ("exact_answer", "recall")
            }
    return {
        "split": split, "fixture_sha256": fixture_hash, "index": metadata, "top_k": TOP_K,
        "jobs": sorted({case["query"].job for case in selected}),
        "query_embedding_seconds": query_embedding_seconds, "methods": results,
        "paired_differences": comparisons,
    }
