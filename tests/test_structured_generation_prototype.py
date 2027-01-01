import csv
import io
import json
import unittest

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from debug.structured_generation.schema import (
    build_evidence_map,
    format_evidence_context,
    sanitize_evidence_text,
)
from debug.structured_generation.validator import parse_and_validate_structured_output


class TestStructuredGenerationPrototype(unittest.TestCase):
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
                "evidence_text": "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V",
            },
            {
                "chunk_id": "c3",
                "paper_id": "1706.03762",
                "page": 8,
                "section": "results",
                "type": "table",
                "evidence_text": "Table 2: Transformer (big) achieves 28.4 BLEU on EN-DE.",
            },
        ]
        self.ev_map = build_evidence_map(self.passages)

    def test_valid_structured_output_and_multiple_claims(self):
        raw = json.dumps({
            "abstain": False,
            "abstention_reason": None,
            "claims": [
                {
                    "claim_id": "C1",
                    "statement": "The encoder has 6 identical layers.",
                    "evidence_ids": ["E1"],
                    "confidence": "high",
                },
                {
                    "claim_id": "C2",
                    "statement": "Scaled dot-product attention divides by sqrt(d_k) and Transformer (big) gets 28.4 BLEU.",
                    "evidence_ids": ["E2", "E3"],
                    "confidence": "medium",
                },
            ],
        })
        res = parse_and_validate_structured_output(raw, self.ev_map)
        self.assertTrue(res["json_valid"])
        self.assertTrue(res["evidence_ids_valid"])
        self.assertTrue(res["citation_rendering_valid"])
        self.assertEqual(res["semantic_support_status"], "unverified_requires_human_review")
        self.assertIn("[E1].", res["rendered_answer"])
        self.assertIn("[E2] [E3].", res["rendered_answer"])
        self.assertEqual([c["evidence_type"] for c in res["citations"]], ["text", "equation", "table"])

    def test_malformed_json_and_missing_fields(self):
        bad_json = parse_and_validate_structured_output("{not valid json", self.ev_map)
        self.assertFalse(bad_json["json_valid"])
        self.assertIn("malformed_json", bad_json["rejection_reason"])
        self.assertEqual(bad_json["rendered_answer"], INSUFFICIENT_EVIDENCE_RESPONSE)

        missing_field = parse_and_validate_structured_output(
            json.dumps({"abstain": False, "claims": [{"claim_id": "C1", "statement": "Hi"}]}),
            self.ev_map,
        )
        self.assertFalse(missing_field["json_valid"])
        self.assertIn("schema_validation_error", missing_field["rejection_reason"])

    def test_unknown_empty_and_duplicate_evidence_ids(self):
        unk = parse_and_validate_structured_output(
            json.dumps({
                "abstain": False,
                "abstention_reason": None,
                "claims": [{"claim_id": "C1", "statement": "Claim.", "evidence_ids": ["E99"], "confidence": "high"}],
            }),
            self.ev_map,
        )
        self.assertTrue(unk["json_valid"])
        self.assertFalse(unk["evidence_ids_valid"])
        self.assertIn("unknown evidence_id E99", unk["rejection_reason"])

        empty = parse_and_validate_structured_output(
            json.dumps({
                "abstain": False,
                "abstention_reason": None,
                "claims": [{"claim_id": "C1", "statement": "Claim.", "evidence_ids": [], "confidence": "high"}],
            }),
            self.ev_map,
        )
        self.assertFalse(empty["evidence_ids_valid"])
        self.assertEqual(empty["claims_without_evidence"], 1)

        dup = parse_and_validate_structured_output(
            json.dumps({
                "abstain": False,
                "abstention_reason": None,
                "claims": [{"claim_id": "C1", "statement": "Claim.", "evidence_ids": ["E1", "E1"], "confidence": "high"}],
            }),
            self.ev_map,
        )
        self.assertFalse(dup["evidence_ids_valid"])
        self.assertIn("duplicate evidence_id E1", dup["rejection_reason"])

    def test_rejects_embedded_section_eid_and_invented_citations_in_statement(self):
        sec_eid = parse_and_validate_structured_output(
            json.dumps({
                "abstain": False,
                "abstention_reason": None,
                "claims": [{"claim_id": "C1", "statement": "As shown in Section [E2], attention scales.", "evidence_ids": ["E2"], "confidence": "high"}],
            }),
            self.ev_map,
        )
        self.assertFalse(sec_eid["evidence_ids_valid"])
        self.assertIn("embedded [E#]", sec_eid["rejection_reason"])

        inv_cite = parse_and_validate_structured_output(
            json.dumps({
                "abstain": False,
                "abstention_reason": None,
                "claims": [{"claim_id": "C1", "statement": "Attention scales [1].", "evidence_ids": ["E2"], "confidence": "high"}],
            }),
            self.ev_map,
        )
        self.assertFalse(inv_cite["evidence_ids_valid"])
        self.assertIn("invented citation string", inv_cite["rejection_reason"])

    def test_explicit_abstention_and_abstention_with_accidental_claims(self):
        ok_abs = parse_and_validate_structured_output(
            json.dumps({"abstain": True, "abstention_reason": "Not in paper.", "claims": []}),
            self.ev_map,
        )
        self.assertTrue(ok_abs["json_valid"])
        self.assertTrue(ok_abs["abstained"])
        self.assertEqual(ok_abs["rendered_answer"], INSUFFICIENT_EVIDENCE_RESPONSE)

        bad_abs = parse_and_validate_structured_output(
            json.dumps({
                "abstain": True,
                "abstention_reason": "Not in paper.",
                "claims": [{"claim_id": "C1", "statement": "Extra claim.", "evidence_ids": ["E1"], "confidence": "low"}],
            }),
            self.ev_map,
        )
        self.assertFalse(bad_abs["json_valid"])
        self.assertEqual(bad_abs["rejection_reason"], "abstention_with_non_empty_claims")

    def test_nul_byte_sanitization_in_evidence_and_csv_roundtrip(self):
        passages_with_nul = [
            {
                "chunk_id": "c_nul",
                "paper_id": "2402.02998",
                "page": 4,
                "section": "the_bloop_algorithm",
                "type": "equation",
                "evidence_text": "min L2 aux s.t. theta in \x00 arg min L1",
            },
            self.passages[1],
        ]
        ev_map = build_evidence_map(passages_with_nul)
        self.assertNotIn("\x00", ev_map["E1"]["evidence_text"])
        ctx = format_evidence_context(ev_map)
        self.assertNotIn("\x00", ctx)
        self.assertIn("[E2]", ctx)

        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["id", "text"])
        w.writeheader()
        w.writerow({"id": "1", "text": sanitize_evidence_text(ctx)})
        buf.seek(0)
        rows = list(csv.DictReader(buf))
        self.assertIn("[E2]", rows[0]["text"])


if __name__ == "__main__":
    unittest.main()
