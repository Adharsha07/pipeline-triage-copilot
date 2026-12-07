from pathlib import Path
import unittest
from unittest.mock import patch

from rag import ROOT, Index, ModelError, answer, load_corpus


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Index(load_corpus(ROOT / "corpus"))

    def test_active_corpus_and_citable_line_numbers(self):
        self.assertEqual(len(list((ROOT / "corpus").glob("*.md"))), 10)
        self.assertNotIn("inventory-retired#recovery", self.index.passages)
        source = self.index.passages["inventory-runbook#check"]
        lines = (ROOT / "corpus" / Path(source.path)).read_text().splitlines()
        self.assertEqual(lines[source.line - 1], f"## check | {source.heading}")
        self.assertEqual(lines[source.line], source.text)

    def test_unknown_job_and_multiple_jobs_abstain(self):
        for question in ("Why did customer import fail?",
                         "Why did billing export and inventory sync fail?"):
            with self.subTest(question=question):
                result = answer(self.index, question)
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertEqual(result["passages"], [])

    def test_observed_signal_does_not_become_a_root_cause(self):
        result = answer(self.index, "Why did the inventory sync stop?", top_k=6)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["missing"], ["diagnosis"])
        self.assertEqual(result["evidence"], [])

    def test_complete_multisource_answer_uses_two_verbatim_passages(self):
        result = answer(
            self.index, "What went wrong with inventory sync and what should I check?", top_k=6,
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual([entry["passage"].id for entry in result["evidence"]],
                         ["inventory-log#observation", "inventory-runbook#check"])
        self.assertTrue(all(entry["passage"].job == "inventory-sync" for entry in result["evidence"]))

    def test_retrieval_cutoff_marks_incomplete_answer(self):
        result = answer(self.index,
                        "What went wrong with inventory sync and what should I check?", top_k=1)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(len(result["missing"]), 1)

    @patch("rag.ollama", return_value={"message": {"content": '{"observation":"fake-id"}'}})
    def test_invalid_model_evidence_reverts_to_extractive_answer(self, _ollama):
        result = answer(self.index, "What did the billing export report before publishing?",
                        use_model=True)
        self.assertEqual(result["mode"], "extractive_fallback")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["evidence"][0]["passage"].id, "billing-log#observation")

    @patch("rag.ollama", return_value={
        "message": {"content": '{"observation":"billing-log#observation"}'},
    })
    def test_valid_model_can_select_only_retrieved_evidence(self, _ollama):
        result = answer(self.index, "What did the billing export report before publishing?",
                        use_model=True)
        self.assertEqual(result["mode"], "model_selected")
        self.assertEqual(result["evidence"][0]["passage"].id, "billing-log#observation")

    @patch("rag.ollama", side_effect=ModelError("unavailable"))
    def test_model_outage_uses_same_verified_evidence(self, _ollama):
        question = "What did the billing export report before publishing?"
        result = answer(self.index, question, use_model=True)
        self.assertEqual(result["mode"], "extractive_fallback")
        self.assertEqual(result["evidence"], answer(self.index, question)["evidence"])

    @patch("rag.vectorize")
    def test_semantic_and_hybrid_share_job_filter(self, vectorize):
        corpus = list(self.index.passages.values())
        vectorize.return_value = [(1.0, 0.0)] * len(corpus)
        index = Index(corpus, embeddings=True)
        for method in ("semantic", "hybrid"):
            matches = index.search("Why did the billing export omit the currency field?",
                                   method=method, job="billing-export", query_vector=(1.0, 0.0))
            self.assertEqual(len(matches), 3)
            self.assertTrue(all(source.job == "billing-export" for source, _ in matches))
