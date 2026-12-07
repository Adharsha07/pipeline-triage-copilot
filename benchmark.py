"""Score frozen retrieval and answer cases separately."""

import argparse
import hashlib
import json
from pathlib import Path

from rag import ANSWER_MODEL, EMBED_MODEL, METHODS, ROOT, Index, answer, load_corpus, vectorize


def evaluate(index, cases, methods, vectors, *, use_model=False):
    results = {}
    for method in methods:
        rows = []
        for case in cases:
            model = use_model and method == "hybrid"
            response = answer(index, case["question"], method=method, use_model=model,
                              query_vector=vectors.get(case["id"]))
            ranked = [p.id for p, _ in response["passages"]]
            cited = [entry["passage"].id for entry in response["evidence"]]
            expected = set(case["required"])
            rank = next((i for i, pid in enumerate(ranked, 1) if pid in expected), None)
            rows.append({
                "id": case["id"], "question": case["question"], "required": case["required"],
                "expected_status": case["status"], "retrieved": ranked, "cited": cited,
                "first_gold_rank": rank, "status": response["status"], "mode": response["mode"],
                "answer_pass": response["status"] == case["status"] and set(cited) == expected,
            })
        eligible = [row for row in rows if row["required"]]
        absent = [row for row in rows if row["expected_status"] == "insufficient_evidence"]
        results[method] = {
            "evidence_cases": len(eligible),
            "all_required_at_3": sum(set(r["required"]) <= set(r["retrieved"]) for r in eligible),
            "gold_passages_found": sum(len(set(r["required"]) & set(r["retrieved"])) for r in eligible),
            "gold_passages_total": sum(len(r["required"]) for r in eligible),
            "mrr_at_3": round(sum(1 / r["first_gold_rank"] for r in eligible
                                  if r["first_gold_rank"]) / len(eligible), 4),
            "exact_answers": sum(row["answer_pass"] for row in rows),
            "correct_abstentions": sum(row["answer_pass"] for row in absent),
            "abstention_cases": len(absent),
            "model_selected": sum(row["mode"] == "model_selected" for row in rows),
            "model_fallbacks": sum(row["mode"] == "extractive_fallback" for row in rows),
            "cases": rows,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyword-only", action="store_true", help="Run without Ollama")
    parser.add_argument("--model", action="store_true", help="Use Qwen on hybrid answers")
    parser.add_argument("--output", type=Path, help="Write case-level results as JSON")
    args = parser.parse_args()
    if args.keyword_only and args.model:
        parser.error("--model requires the full benchmark")
    fixture = (ROOT / "benchmarks/questions.json").read_bytes()
    cases = json.loads(fixture)
    methods = ("keyword",) if args.keyword_only else METHODS
    index = Index(load_corpus(ROOT / "corpus"), embeddings=not args.keyword_only)
    vectors = {} if args.keyword_only else dict(zip(
        (case["id"] for case in cases),
        vectorize([case["question"] for case in cases], query=True), strict=True,
    ))
    results = evaluate(index, cases, methods, vectors)
    if args.model:
        results["hybrid_extractive"] = results["hybrid"]
        results["hybrid_model"] = evaluate(index, cases, ("hybrid",), vectors,
                                           use_model=True)["hybrid"]
        del results["hybrid"]
    payload = {
        "corpus_passages": len(index.passages), "question_count": len(cases), "top_k": 3,
        "questions_sha256": hashlib.sha256(fixture).hexdigest(),
        "embedding_model": None if args.keyword_only else EMBED_MODEL,
        "answer_model": ANSWER_MODEL if args.model else None, "methods": results,
    }
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for method, row in results.items():
        print(f"{method:18} all sources {row['all_required_at_3']}/{row['evidence_cases']} | "
              f"gold passages {row['gold_passages_found']}/{row['gold_passages_total']} | "
              f"MRR {row['mrr_at_3']:.4f} | exact answers {row['exact_answers']}/{len(cases)} | "
              f"abstained {row['correct_abstentions']}/{row['abstention_cases']} | "
              f"model selections {row['model_selected']} | fallbacks {row['model_fallbacks']}")


if __name__ == "__main__":
    main()
