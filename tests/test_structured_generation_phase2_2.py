import json
import unittest

from debug.structured_generation.schema import build_evidence_map
from debug.structured_generation.validator import validate_sufficiency_assessment_v2_2


class TestStructuredGenerationPhase22(unittest.TestCase):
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

    def test_all_required_facts_covered_and_nul_sanitized(self):
        raw = json.dumps({
            "required_facts": [
                {"fact_id": "F1", "description": "Number of encoder layers"},
                {"fact_id": "F2", "description": "Attention scaling factor"},
            ],
            "supported_facts": [
                {"fact_id": "F1", "evidence_id": "E1", "quote": "stack of N = 6 identical layers"},
                {"fact_id": "F2", "evidence_id": "E2", "quote": "scale the dot products by  1 / sqrt(d_k)"},
            ],
            "reason": None,
        })
        res = validate_sufficiency_assessment_v2_2(raw, self.ev_map)
        self.assertTrue(res["sufficiency_json_valid"])
        self.assertTrue(res["sufficiency_passed"])
        self.assertEqual(res["derived_missing_fact_ids"], [])
        self.assertEqual(res["approved_evidence_ids"], ["E1", "E2"])
        self.assertEqual(res["semantic_support_status"], "unverified_exact_quote_only")

    def test_one_required_fact_missing_or_multiple_quotes_for_same_fact(self):
        missing_one = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [
                    {"fact_id": "F1", "description": "Number of encoder layers"},
                    {"fact_id": "F2", "description": "Attention scaling factor"},
                ],
                "supported_facts": [
                    {"fact_id": "F1", "evidence_id": "E1", "quote": "stack of N = 6 identical layers"},
                ],
                "reason": "F2 not found.",
            }),
            self.ev_map,
        )
        self.assertFalse(missing_one["sufficiency_passed"])
        self.assertEqual(missing_one["derived_missing_fact_ids"], ["F2"])

        multi_same_fact = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [
                    {"fact_id": "F1", "description": "Number of encoder layers"},
                    {"fact_id": "F2", "description": "Attention scaling factor"},
                ],
                "supported_facts": [
                    {"fact_id": "F1", "evidence_id": "E1", "quote": "stack of N = 6 identical layers"},
                    {"fact_id": "F1", "evidence_id": "E1", "quote": "Each layer has two sub-layers"},
                ],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(multi_same_fact["sufficiency_passed"])
        self.assertEqual(multi_same_fact["derived_missing_fact_ids"], ["F2"])

    def test_unknown_fact_id_unknown_eid_fabricated_quote_duplicate_id_and_unanswerable(self):
        unk_fid = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "Fact A"}],
                "supported_facts": [{"fact_id": "F9", "evidence_id": "E1", "quote": "N = 6"}],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(unk_fid["sufficiency_passed"])
        self.assertIn("unknown fact_id F9", unk_fid["rejection_reason"])

        unk_eid = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "Fact A"}],
                "supported_facts": [{"fact_id": "F1", "evidence_id": "E9", "quote": "N = 6"}],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(unk_eid["sufficiency_passed"])
        self.assertIn("unknown evidence_id E9", unk_eid["rejection_reason"])

        fab = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "Fact A"}],
                "supported_facts": [{"fact_id": "F1", "evidence_id": "E1", "quote": "N = 99 layers"}],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(fab["sufficiency_passed"])
        self.assertEqual(fab["exact_quote_validation_rate"], 0.0)

        dup_req = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [
                    {"fact_id": "F1", "description": "Fact A"},
                    {"fact_id": "F1", "description": "Fact B"},
                ],
                "supported_facts": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(dup_req["sufficiency_passed"])
        self.assertIn("duplicate_required_fact_id", dup_req["rejection_reason"])

        unans = validate_sufficiency_assessment_v2_2(
            json.dumps({
                "required_facts": [{"fact_id": "F1", "description": "ImageNet Top-1 accuracy"}],
                "supported_facts": [],
                "reason": "ImageNet is not reported.",
            }),
            self.ev_map,
        )
        self.assertTrue(unans["sufficiency_json_valid"])
        self.assertFalse(unans["sufficiency_passed"])
        self.assertEqual(unans["derived_missing_fact_ids"], ["F1"])


if __name__ == "__main__":
    unittest.main()
