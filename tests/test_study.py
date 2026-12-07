from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rag import Index
from study.evaluation import aggregate, evaluate_case, paired_job_bootstrap
from study.fixture import fixture
from study.retrieval import (
    ModelError, classify_evidence, facet_query, open_store, prepare_store, respond, verify_model,
)


class PointInTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, rows, cls.digest, cls.fixture_digest = fixture()
        cls.cases = {x["id"]: x for x in rows}
        cls.index = Index(cls.docs)
        cls.index.vectors = {doc.id: (1.0, 0.0) for doc in cls.docs}

    def case(self, key):
        return self.cases["settlement-rollup/" + key]

    def test_job_splits_and_qrels_have_valid_temporal_evidence(self):
        by_split = {split: {x["query"].job for x in self.cases.values() if x["split"] == split}
                    for split in ("dev", "test")}
        self.assertFalse(by_split["dev"] & by_split["test"])
        self.assertEqual((len(by_split["dev"]), len(by_split["test"])), (2, 6))
        self.assertEqual(len(self.cases), 96)
        for row in self.cases.values():
            with self.subTest(case=row["id"]):
                eligible, _ = classify_evidence(self.docs, row["query"])
                self.assertTrue(set(row["required"]) <= eligible)

    def test_historical_applicability_is_based_on_event_date(self):
        query = self.case("historical-recovery")["query"]
        eligible, excluded = classify_evidence(self.docs, query)
        self.assertIn("settlement-rollup/runbook-recovery@1", eligible)
        self.assertEqual(excluded["settlement-rollup/runbook-recovery@3"],
                         "outside_effective_window")
        self.assertEqual(excluded["settlement-rollup/jul-log@1"], "different_incident")

    def test_backdated_revision_appears_only_after_publication(self):
        query = self.case("early-recovery")["query"]
        early, excluded = classify_evidence(self.docs, query)
        self.assertIn("settlement-rollup/runbook-recovery@2", early)
        self.assertEqual(excluded["settlement-rollup/runbook-recovery@3"], "not_yet_published")
        late, excluded = classify_evidence(self.docs, replace(query, as_of="2025-08-20"))
        self.assertIn("settlement-rollup/runbook-recovery@3", late)
        self.assertEqual(excluded["settlement-rollup/runbook-recovery@2"], "superseded_revision")

    def test_unpublished_and_provisional_reviews_cannot_confirm_a_cause(self):
        early = self.case("early-cause")["query"]
        ids, excluded = classify_evidence(self.docs, early)
        self.assertIn("settlement-rollup/jul-log@1", ids)
        self.assertEqual(excluded["settlement-rollup/jul-review@1"], "provisional_evidence")
        self.assertEqual(excluded["settlement-rollup/jul-review@2"], "not_yet_published")
        actual = respond(self.index, early, "temporal_keyword")
        self.assertEqual(actual["status"], "partial")
        self.assertEqual(actual["missing"], ["diagnosis"])

    def test_lab_request_does_not_admit_production_logs(self):
        query = self.case("lab-log")["query"]
        _, excluded = classify_evidence(self.docs, query)
        self.assertEqual(excluded["settlement-rollup/jul-log@1"], "different_environment")

    def test_mismatched_incident_date_excludes_log(self):
        query = replace(self.case("latest-check")["query"], event_date="2025-07-17")
        _, excluded = classify_evidence(self.docs, query)
        self.assertEqual(excluded["settlement-rollup/jul-log@1"], "outside_effective_window")

    def test_facet_allocation_preserves_budget_and_provenance(self):
        row = self.case("full-triage")
        query = row["query"]
        vectors = {text: (1.0, 0.0)
                   for text in (query.question, *(facet_query(query, facet) for facet in query.facets))}
        result = evaluate_case(self.index, row, "temporal_faceted", vectors)
        self.assertEqual(len(result["retrieved"]), 3)
        self.assertEqual({item["facet"] for item in result["retrieved"]}, set(query.facets))
        self.assertEqual(result["ineligible_hits"], 0)

    def test_store_roundtrip_and_guards(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "evidence.sqlite"
            metadata = prepare_store(db, self.docs, self.digest, embeddings=False)
            index, loaded = open_store(db, expected_hash=self.digest)
            self.assertEqual(metadata, loaded)
            self.assertEqual(set(self.index.passages), set(index.passages))
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare_store(db, self.docs, self.digest, embeddings=False)
            with self.assertRaisesRegex(ValueError, "differs"):
                open_store(db, expected_hash="wrong-fixture")

    @patch("study.retrieval.embedding_digest", return_value="wrong-digest")
    def test_index_rejects_embedding_version_drift(self, _digest):
        with self.assertRaises(ModelError):
            verify_model({"embedding_width": 768, "embedding_model": "nomic-embed-text:latest",
                          "embedding_digest": "index-digest"})

    def test_bootstrap_is_paired_and_repeatable(self):
        field = "exact_answer"
        old = [{"id": job, "job": job, field: False} for job in ("alpha", "beta")]
        new = [dict(row, exact_answer=True) for row in reversed(old)]
        delta = paired_job_bootstrap(old, new, field)
        self.assertEqual(delta, paired_job_bootstrap(old, new, field))
        self.assertEqual(delta["delta"], 1)
        self.assertEqual(delta["interval_95_percent"], [1, 1])
        self.assertEqual(delta["job_clusters"], 2)

    def test_correct_abstention_scored_separately_from_retrieval(self):
        row = evaluate_case(self.index, self.case("unpublished-log"), "temporal_keyword", {})
        summary = aggregate([row])
        self.assertEqual(summary["correct_abstentions"], 1)
        self.assertEqual(summary["evidence_cases"], 0)
        self.assertIsNone(summary["macro_recall_at_3"])
