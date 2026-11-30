import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.evaluation.qa_evaluator import (
    QAEvaluator,
    compute_source_alignment,
    load_chunk_snapshot,
    load_qa_dataset,
    parse_judge_output,
    save_evaluation_results,
    validate_citations_against_snapshot,
)
from app.generation.llm import LLMService, LLMServiceError


class TestLLMServiceReproducibility(unittest.TestCase):

    def test_default_options_include_seed_and_preserve_merge(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(content="OK")
        )
        llm = LLMService(client=client, options={"temperature": 0.2})
        llm.generate("sys", "usr", options={"num_predict": 128})

        opts = client.chat.call_args.kwargs["options"]
        self.assertEqual(opts["seed"], 42)
        self.assertEqual(opts["temperature"], 0.2)
        self.assertEqual(opts["num_predict"], 128)
        self.assertEqual(opts["top_p"], 0.9)
        self.assertEqual(opts["repeat_penalty"], 1.1)


class TestQAEvaluation(unittest.TestCase):

    def setUp(self):
        self.snapshot_chunks = {
            "1706.03762_chunk_5": {
                "id": "1706.03762_chunk_5",
                "document": "Section: model_architecture\n\nEncoder: N = 6 identical layers.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "model_architecture",
                    "page": 3,
                },
            }
        }
        self.example = {
            "id": "qa_01",
            "question": "How many layers does the encoder have?",
            "reference_answer": "The encoder has N = 6 identical layers.",
            "supporting_evidence": [
                {
                    "chunk_id": "1706.03762_chunk_5",
                    "paper_id": "1706.03762",
                    "section": "model_architecture",
                    "page": 3,
                    "quote": "Encoder: N = 6 identical layers.",
                }
            ],
            "required_facts": ["Encoder has N = 6 identical layers."],
        }

    def test_dataset_and_snapshot_loading(self):
        dataset = load_qa_dataset("debug/qa_evaluation_draft.json")
        snapshot = load_chunk_snapshot("debug/stored_chunks_condition_B.json")
        self.assertEqual(len(dataset), 10)
        self.assertEqual(len(snapshot), 26)
        self.assertIn("required_facts", dataset[0])
        self.assertIn("supporting_evidence", dataset[0])

    def test_citation_source_validation_and_alignment(self):
        citations = [
            {
                "evidence_id": "E1",
                "paper_id": "1706.03762",
                "section": "model_architecture",
                "page": 3,
                "chunk_id": "1706.03762_chunk_5",
            },
            {
                "evidence_id": "E2",
                "paper_id": "1706.03762",
                "section": "abstract",
                "page": 1,
                "chunk_id": "nonexistent_chunk_99",
            },
        ]
        snap_val = validate_citations_against_snapshot(
            citations, self.snapshot_chunks
        )
        self.assertEqual(
            snap_val["valid_snapshot_chunk_ids"], ["1706.03762_chunk_5"]
        )
        self.assertEqual(
            snap_val["missing_snapshot_chunk_ids"], ["nonexistent_chunk_99"]
        )
        self.assertFalse(snap_val["all_cited_in_snapshot"])

        align = compute_source_alignment(
            citations, self.example["supporting_evidence"]
        )
        self.assertEqual(align["aligned_chunk_ids"], ["1706.03762_chunk_5"])
        self.assertAlmostEqual(align["source_precision"], 0.5)
        self.assertAlmostEqual(align["source_recall"], 1.0)
        self.assertFalse(align["exact_source_match"])

    def test_parse_judge_output_valid_and_fenced(self):
        raw = """```json
        {
          "required_facts_assessment": [
            {"fact": "Encoder has N = 6 identical layers.", "covered": true, "explanation": "Stated."}
          ],
          "unsupported_claims": [],
          "supported_by_supplied_evidence": true,
          "semantic_citation_correct": true,
          "notes": "Accurate."
        }
        ```"""
        parsed = parse_judge_output(raw, self.example["required_facts"])
        self.assertEqual(parsed["judge_status"], "valid")
        self.assertEqual(parsed["facts_covered_count"], 1)
        self.assertEqual(parsed["facts_coverage_rate"], 1.0)
        self.assertTrue(parsed["supported_by_supplied_evidence"])
        self.assertTrue(parsed["semantic_citation_correct"])
        self.assertEqual(parsed["unsupported_claims"], [])

    def test_malformed_judge_output_handled_safely(self):
        for bad in ["not json at all", "", '{"required_facts_assessment": "wrong"}']:
            parsed = parse_judge_output(bad, self.example["required_facts"])
            self.assertEqual(parsed["judge_status"], "malformed_output")
            self.assertIsNone(parsed["facts_coverage_rate"])
            self.assertIsNone(parsed["supported_by_supplied_evidence"])

    def test_abstention_skips_judge_and_records_metrics(self):
        mock_qa = Mock()
        mock_qa.answer.return_value = {
            "answer": "I couldn't find sufficient evidence.",
            "citations": [],
            "insufficient_evidence": True,
            "citation_errors": [],
        }
        mock_judge = Mock()
        mock_judge.model = "qwen2.5:3b"

        evaluator = QAEvaluator(
            qa_system=mock_qa,
            judge_llm=mock_judge,
            snapshot_chunks=self.snapshot_chunks,
        )
        report = evaluator.evaluate_dataset([self.example])

        mock_judge.generate.assert_not_called()
        res = report["results"][0]
        self.assertTrue(res["abstained"])
        self.assertEqual(
            res["provisional_llm_judge"]["judge_status"], "skipped_abstention"
        )
        self.assertEqual(report["aggregate_metrics"]["abstention_count"], 1)
        self.assertEqual(report["aggregate_metrics"]["abstention_rate"], 1.0)

    def test_generation_failure_and_result_serialization(self):
        mock_qa = Mock()
        mock_qa.answer.side_effect = LLMServiceError("Ollama down")
        mock_judge = Mock()
        mock_judge.model = "qwen2.5:3b"

        evaluator = QAEvaluator(
            qa_system=mock_qa,
            judge_llm=mock_judge,
            snapshot_chunks=self.snapshot_chunks,
        )
        report = evaluator.evaluate_dataset([self.example])

        self.assertEqual(report["aggregate_metrics"]["generation_failures"], 1)
        self.assertEqual(
            report["results"][0]["provisional_llm_judge"]["judge_status"],
            "skipped_generation_error",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "qa_eval_out.json")
            save_evaluation_results(report, out_file)
            with open(out_file, encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["aggregate_metrics"]["total_examples"], 1)
            self.assertIn("provisional_warning", loaded)


if __name__ == "__main__":
    unittest.main()
