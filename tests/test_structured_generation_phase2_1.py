import json
import unittest

from debug.structured_generation.schema import build_evidence_map
from debug.structured_generation.validator import validate_sufficiency_assessment_v2_1


class TestStructuredGenerationPhase21(unittest.TestCase):
    def setUp(self):
        self.ev_map = build_evidence_map([
            {
                "chunk_id": "c1",
                "paper_id": "1706.03762",
                "page": 3,
                "section": "model_architecture",
                "type": "text",
                "evidence_text": "The encoder is composed of a stack of N = 6 identical layers. Each layer has two sub-layers.",
            },
            {
                "chunk_id": "c2",
                "paper_id": "1706.03762",
                "page": 4,
                "section": "attention",
                "type": "equation",
                "evidence_text": "We scale the dot products by \x00 1 / sqrt(d_k).",
            },
        ])

    def test_valid_phase2_1_assessment_passes_and_derives_sufficiency(self):
        raw = json.dumps({
            "required_facts": [
                {"fact_id": "F1", "description": "Number of encoder layers"},
                {"fact_id": "F2", "description": "Attention scaling factor"},
            ],
            "supported_facts": [
                {"fact_id": "F1", "evidence_id": "E1", "quote": "stack of N = 6 identical layers"},
                {"fact_id": "F2", "evidence_id": "E2", "quote": "scale the dot products by  1 / sqrt(d_k)"},
            ],
            "missing_fact_ids": [],
            "reason": None,
        })
        res = validate_sufficiency_assessment_v2_1(raw, self.ev_map)
        self.assertTrue(res["sufficiency_json_valid"])
        self.assertTrue(res["sufficiency_passed"])
        self.assertEqual(res["covered_fact_ids"], ["F1", "F2"])
        self.assertEqual(res["uncovered_fact_ids"], [])
        self.assertEqual(res["approved_evidence_ids"], ["E1", "E2"])
        self.assertEqual(res["exact_quote_validation_rate"], 1.0)
        self.assertEqual(res["semantic_support_status"], "unverified_exact_quote_only")

    def test_two_quotes_for_f1_cannot_satisfy_f2(self):
        raw = json.dumps({
            "required_facts": [
                {"fact_id": "F1", "description": "Number of encoder layers"},
                {"fact_id": "F2", "description": "Attention scaling factor"},
            ],
            "supported_facts": [
                {"fact_id": "F1", "evidence_id": "E1", "quote": "stack of N = 6 identical layers"},
                {"fact_id": "F1", "evidence_id": "E1", "quote": "Each layer has two sub-layers"},
            ],
            "missing_fact_ids": [],
            "reason": None,
        })
        res = validate_sufficiency_assessment_v2_1(raw, self.ev_map)
        self.assertTrue(res["sufficiency_json_valid"])
        self.assertFalse(res["sufficiency_passed"])
        self.assertEqual(res["uncovered_fact_ids"], ["F2"])
        self.assertIn("uncovered_required_fact_ids", res["rejection_reason"])

    def test_rejects_duplicate_fact_ids_unknown_refs_and_bad_quotes(self):
        dup_id = validate_sufficiency_assessment_v2_1(
            json.dumps({
                "required_facts": [
                    {"fact_id": "F1", "description": "Fact A"},
                    {"fact_id": "F1", "description": "Fact B"},
                ],
                "supported_facts": [],
                "missing_fact_ids": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(dup_id["sufficiency_passed"])
        self.assertIn("duplicate_required_fact_id", dup_id["rejection_reason"])

        unk_sup_fid = validate_sufficiency_assessment_v2_1(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "Fact A"}],
                "supported_facts": [{"fact_id": "F9", "evidence_id": "E1", "quote": "N = 6"}],
                "missing_fact_ids": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(unk_sup_fid["sufficiency_passed"])
        self.assertIn("unknown fact_id F9", unk_sup_fid["rejection_reason"])

        unk_miss_fid = validate_sufficiency_assessment_v2_1(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "Fact A"}],
                "supported_facts": [],
                "missing_fact_ids": ["F99"],
                "reason": "missing",
            }),
            self.ev_map,
        )
        self.assertFalse(unk_miss_fid["sufficiency_passed"])
        self.assertIn("unknown_missing_fact_id", unk_miss_fid["rejection_reason"])

        bad_quote = validate_sufficiency_assessment_v2_1(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "Fact A"}],
                "supported_facts": [{"fact_id": "F1", "evidence_id": "E1", "quote": "N = 99 layers"}],
                "missing_fact_ids": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(bad_quote["sufficiency_passed"])
        self.assertEqual(bad_quote["exact_quote_validation_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
