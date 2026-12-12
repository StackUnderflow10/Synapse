import csv
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from debug.context_budget_audit import audit_context_budgets, resolve_context_counter
from debug.human_review_dashboard import (
    ANSWER_LABEL_FIELDS,
    create_review_server,
    export_completed_annotations,
    initialize_review_workspace,
    save_answer_annotation,
    save_mapping_annotation,
    validate_all_annotations,
)
from debug.numerical_relationship_verifier_v2 import (
    verify_equation_claim_v2,
    verify_number_against_table_v2,
    verify_numerical_and_structured_v2,
)


def _make_dummy_queues(src_dir: Path) -> None:
    m_fields = [
        "span_id", "question_id", "paper_id", "question_text", "original_gold_quote",
        "gold_role", "page", "evidence_type", "v2_candidate_chunk_ids",
        "v3_1_candidate_chunk_ids", "extraction_method", "review_requirement",
        "mapping_ambiguity", "source_bbox", "full_page_image_path", "crop_image_path",
        "extracted_text_preview", "structured_extraction_preview", "proposed_mapping",
        "human_approved_mapping", "human_evidence_type_correction",
        "human_decision_category", "human_corrected_content", "reviewer_identity",
        "reviewer_notes", "human_review_status",
    ]
    with open(src_dir / "human_mapping_review_queue.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=m_fields)
        w.writeheader()
        w.writerow({k: "" for k in m_fields} | {
            "span_id": "q1:gold_direct:0", "question_id": "q1", "paper_id": "p1",
            "question_text": "Q?", "original_gold_quote": "Quote", "gold_role": "gold_direct",
            "page": "1", "evidence_type": "text",
        })

    a_fields = [
        "question_id", "paper_id", "answerable", "question_type", "arm", "question",
        "expected_answer", "generation_outcome", "semantic_output_kind", "context_tokens",
        "raw_model_output", "post_gate_answer", "retrieved_evidence_text",
        *ANSWER_LABEL_FIELDS, "human_reviewer_notes",
    ]
    with open(src_dir / "human_answer_review_queue.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=a_fields)
        w.writeheader()
        for arm in ("arm_a_v2_only", "arm_b_v2_sidecar", "arm_c_v2_budget_control"):
            w.writerow({k: "" for k in a_fields} | {
                "question_id": "q1", "paper_id": "p1", "answerable": "True",
                "question_type": "definition", "arm": arm, "question": "Q?",
                "expected_answer": "Exp", "generation_outcome": "answered_with_citations",
                "semantic_output_kind": "substantive_answer", "context_tokens": "100",
                "raw_model_output": "Ans [E1].", "post_gate_answer": "Ans [E1].",
                "retrieved_evidence_text": "[E1] text",
            })


class TestHumanReviewAndHardening(unittest.TestCase):
    def test_dashboard_incremental_save_resume_blinding_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            rev_dir = tmp_path / "rev"
            src_dir.mkdir()
            _make_dummy_queues(src_dir)
            orig_map_bytes = (src_dir / "human_mapping_review_queue.csv").read_bytes()
            orig_ans_bytes = (src_dir / "human_answer_review_queue.csv").read_bytes()

            val = initialize_review_workspace(src_dir, rev_dir, seed=42)
            self.assertTrue(val["valid"])
            self.assertEqual(val["progress"]["mapping_review"]["pending"], 1)
            self.assertEqual(val["progress"]["answer_review"]["pending"], 3)

            # Invalid mapping category must raise
            with self.assertRaises(ValueError):
                save_mapping_annotation(rev_dir, {
                    "span_id": "q1:gold_direct:0",
                    "reviewer_identity": "tester",
                    "human_decision_category": "invalid_cat",
                    "human_approved_mapping": "c1",
                    "human_review_status": "reviewed",
                })

            # Valid incremental mapping save
            val2 = save_mapping_annotation(rev_dir, {
                "span_id": "q1:gold_direct:0",
                "reviewer_identity": "tester",
                "human_decision_category": "correct_prose_representation",
                "human_approved_mapping": "c1",
                "human_review_status": "reviewed",
            })
            self.assertEqual(val2["progress"]["mapping_review"]["reviewed"], 1)

            # Invalid answer label must raise
            with self.assertRaises(ValueError):
                save_answer_annotation(rev_dir, {
                    "question_id": "q1",
                    "anonymous_arm_label": "X",
                    "reviewer_identity": "tester",
                    "human_review_status": "reviewed",
                    **{f: "bad_val" for f in ANSWER_LABEL_FIELDS},
                })

            # Start HTTP server, verify arm is hidden while incomplete, save via HTTP, then resume
            srv = create_review_server(src_dir, rev_dir, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                state = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state").read())
                self.assertTrue(all(r["revealed_arm"] is None for r in state["answer_rows"]))
                self.assertEqual({r["anonymous_arm_label"] for r in state["answer_rows"]}, {"X", "Y", "Z"})

                for lbl in ("X", "Y", "Z"):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/save_answer",
                        data=json.dumps({
                            "question_id": "q1",
                            "anonymous_arm_label": lbl,
                            "reviewer_identity": "tester",
                            "human_review_status": "reviewed",
                            **{f: "yes" for f in ANSWER_LABEL_FIELDS},
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = json.loads(urllib.request.urlopen(req).read())
                    self.assertTrue(resp["ok"])
            finally:
                srv.shutdown()
                srv.server_close()

            # Resume in a fresh workspace call and export completed
            resumed = validate_all_annotations(rev_dir)
            self.assertTrue(resumed["progress"]["all_answer_reviews_complete"])
            exp = export_completed_annotations(rev_dir, rev_dir / "exports")
            self.assertEqual(exp["completed_mapping_count"], 1)
            self.assertEqual(exp["completed_answer_count"], 3)

            # Original queue CSVs strictly untouched
            self.assertEqual((src_dir / "human_mapping_review_queue.csv").read_bytes(), orig_map_bytes)
            self.assertEqual((src_dir / "human_answer_review_queue.csv").read_bytes(), orig_ans_bytes)

    def test_table_verifier_v2_comprehensive_cases(self):
        headers = ["Corpus", "Train", "Classes", "Unlabeled", "Accuracy"]
        rows = [
            ["CIC", "10000", "118", "14790", "84.25"],
            ["IFLYTEK", "12133", "119", "10000", "60.50"],
            ["TNEWS", "53360", "15", "10000", "55.10"],
        ]

        # 1. Correct row & column (including comma-separated and decimal)
        ok1 = verify_number_against_table_v2("14,790", "cic has 14,790 unlabeled samples.", headers, rows)
        self.assertEqual(ok1["status"], "relationship_validated")
        ok2 = verify_number_against_table_v2("84.25", "cic accuracy is 84.25.", headers, rows)
        self.assertEqual(ok2["status"], "relationship_validated")

        # 2. Correct number, incorrect column (CIC 14,790 -> Classes instead of Unlabeled)
        bad_col = verify_number_against_table_v2("14,790", "cic has 14,790 classes.", headers, rows)
        self.assertEqual(bad_col["status"], "numerical_relationship_mismatch")

        # 3. Correct number, incorrect row (118 belongs to CIC, not IFLYTEK)
        bad_row = verify_number_against_table_v2("118", "iflytek has 118 classes.", headers, rows)
        self.assertEqual(bad_row["status"], "numerical_relationship_mismatch")

        # 4. Number not in cited table (e.g. present only in another table)
        not_found = verify_number_against_table_v2("99999", "cic has 99999 classes.", headers, rows)
        self.assertEqual(not_found["status"], "number_not_found_in_cited_evidence")

        # 5. Multiple occurrences of 10000 -> unspecified row/col must NOT auto-validate
        unspec = verify_number_against_table_v2("10000", "there are 10000 samples.", headers, rows)
        self.assertEqual(unspec["status"], "number_found_relationship_unverified")

        # 6. Merged / duplicate headers -> ambiguous_table_structure
        dup_hdr = verify_number_against_table_v2("118", "cic has 118 classes.", ["Corpus", "Classes", "Classes"], [["CIC", "118", "10"]])
        self.assertEqual(dup_hdr["status"], "ambiguous_table_structure")

        # 7. Misaligned cell row -> ambiguous_table_structure
        misaligned = verify_number_against_table_v2("118", "cic has 118 classes.", headers, [["CIC", "118"]])
        self.assertEqual(misaligned["status"], "ambiguous_table_structure")

        # 8. Table requiring visual review -> requires_visual_review
        req_rev = verify_number_against_table_v2("118", "cic has 118 classes.", headers, rows, requires_visual_review=True)
        self.assertEqual(req_rev["status"], "requires_visual_review")

    def test_equation_verifier_v2_and_budget_audit(self):
        eq_res = verify_equation_claim_v2(
            "By Eq. (1), e_x = sum p_i^x log p_i^x.",
            {"equation_number": "1", "latex": "e_x = \\sum p_i^x \\log p_i^x", "requires_visual_review": True},
        )
        self.assertEqual(eq_res["status"], "requires_visual_review")
        self.assertEqual(eq_res["semantic_mathematical_correctness"], "pending_human_review")

        ok_tok, method, disclosure, _ = resolve_context_counter()
        self.assertFalse(ok_tok)
        self.assertEqual(method, "lexical_subword_proxy_v1")
        self.assertIn("NOT a model tokenizer", disclosure)

        exp_dir = Path("benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957")
        if exp_dir.exists():
            audit = audit_context_budgets(exp_dir)
            self.assertEqual(audit["total_questions"], 60)
            self.assertEqual(audit["within_tolerance_count"] + audit["outside_tolerance_count"], 60)


if __name__ == "__main__":
    unittest.main()
