import json
import unittest

from debug.structured_generation.prompts import STRUCTURED_QA_SYSTEM_PROMPT_v2
from debug.structured_generation.schema import build_evidence_map
from debug.structured_generation.validator import (
    parse_and_validate_structured_output,
    validate_sufficiency_assessment,
)


class TestStructuredGenerationPhase2(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {
                "chunk_id": "c1",
                "paper_id": "1706.03762",
                "page": 3,
                "section": "model_architecture",
                "type": "text",
                "evidence_text": "The encoder is composed of a stack of N = 6 identical layers.",
            },
            {
                "chunk_id": "c2",
                "paper_id": "1706.03762",
                "page": 4,
                "section": "attention",
                "type": "equation",
                "evidence_text": "We scale the dot products by \x00 1 / sqrt(d_k).",
            },
        ]
        self.ev_map = build_evidence_map(self.passages)

    def test_valid_sufficiency_and_nul_sanitized_quote_match(self):
        raw = json.dumps({
            "sufficient": True,
            "required_facts": ["Number of encoder layers", "Attention scaling factor"],
            "supported_facts": [
                {
                    "fact": "Number of encoder layers",
                    "evidence_id": "E1",
                    "quote": "stack of N = 6 identical layers",
                },
                {
                    "fact": "Attention scaling factor",
                    "evidence_id": "E2",
                    "quote": "scale the dot products by  1 / sqrt(d_k)",
                },
            ],
            "missing_facts": [],
            "reason": None,
        })
        res = validate_sufficiency_assessment(raw, self.ev_map)
        self.assertTrue(res["sufficiency_json_valid"])
        self.assertTrue(res["sufficiency_passed"])
        self.assertEqual(res["exact_quote_validation_rate"], 1.0)
        self.assertEqual(res["approved_evidence_ids"], ["E1", "E2"])
        self.assertEqual(res["semantic_support_status"], "unverified_exact_quote_only")

    def test_fails_closed_on_malformed_or_insufficient_or_missing_facts(self):
        mal = validate_sufficiency_assessment("{bad", self.ev_map)
        self.assertFalse(mal["sufficiency_json_valid"])
        self.assertFalse(mal["sufficiency_passed"])

        insuff = validate_sufficiency_assessment(
            json.dumps({
                "sufficient": False,
                "required_facts": ["ImageNet accuracy"],
                "supported_facts": [],
                "missing_facts": ["ImageNet accuracy"],
                "reason": "Not in paper.",
            }),
            self.ev_map,
        )
        self.assertTrue(insuff["sufficiency_json_valid"])
        self.assertFalse(insuff["sufficiency_passed"])

        missing_nonempty = validate_sufficiency_assessment(
            json.dumps({
                "sufficient": True,
                "required_facts": ["f1"],
                "supported_facts": [{"fact": "f1", "evidence_id": "E1", "quote": "N = 6"}],
                "missing_facts": ["f2"],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(missing_nonempty["sufficiency_passed"])

        too_few = validate_sufficiency_assessment(
            json.dumps({
                "sufficient": True,
                "required_facts": ["f1", "f2"],
                "supported_facts": [{"fact": "f1", "evidence_id": "E1", "quote": "N = 6"}],
                "missing_facts": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(too_few["sufficiency_passed"])

    def test_fails_closed_on_unknown_eid_or_fabricated_quote(self):
        unk = validate_sufficiency_assessment(
            json.dumps({
                "sufficient": True,
                "required_facts": ["f1"],
                "supported_facts": [{"fact": "f1", "evidence_id": "E9", "quote": "N = 6"}],
                "missing_facts": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(unk["sufficiency_passed"])
        self.assertIn("unknown evidence_id E9", unk["rejection_reason"])

        fab = validate_sufficiency_assessment(
            json.dumps({
                "sufficient": True,
                "required_facts": ["f1"],
                "supported_facts": [{"fact": "f1", "evidence_id": "E1", "quote": "N = 12 layers"}],
                "missing_facts": [],
                "reason": None,
            }),
            self.ev_map,
        )
        self.assertFalse(fab["sufficiency_passed"])
        self.assertEqual(fab["exact_quote_validation_rate"], 0.0)
        self.assertIn("not exact substring", fab["rejection_reason"])

    def test_stage_b_restricted_to_approved_evidence_ids_and_no_placeholder(self):
        self.assertNotIn("Concise atomic factual claim", STRUCTURED_QA_SYSTEM_PROMPT_v2)
        approved_map = {"E1": self.ev_map["E1"]}
        # Stage B trying to cite E2 (not approved by Stage A) must be rejected
        raw_b = json.dumps({
            "abstain": False,
            "abstention_reason": None,
            "claims": [{"claim_id": "C1", "statement": "Scaling is 1/sqrt(d_k).", "evidence_ids": ["E2"], "confidence": "high"}],
        })
        res_b = parse_and_validate_structured_output(raw_b, approved_map)
        self.assertFalse(res_b["evidence_ids_valid"])
        self.assertIn("unknown evidence_id E2", res_b["rejection_reason"])


if __name__ == "__main__":
    unittest.main()
