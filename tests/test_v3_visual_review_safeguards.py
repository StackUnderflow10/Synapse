import unittest
from pathlib import Path

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from app.ingestion.chunker_v3 import PaperChunkerV3, mark_chunk_visually_verified
from app.ingestion.pdf_parser_v3 import PDFParserV3
from debug.v3_retrieval_safeguards import (
    V3BM25Index,
    build_v3_evidence_context,
    measure_v3_review_flag_coverage,
    prepare_v3_generation_context,
    run_v3_grounded_qa,
)

PDF_2111 = Path("debug/paper_preflight/pdfs/2111.08647v2.pdf")
PDF_2305 = Path("debug/paper_preflight/pdfs/2305.13062v5.pdf")
PDF_2402_02998 = Path("debug/paper_preflight/pdfs/2402.02998v2.pdf")


class _StubLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.last_user_prompt = ""
        self.call_count = 0

    def generate(self, system_prompt: str, user_prompt: str, options=None) -> str:
        self.call_count += 1
        self.last_user_prompt = user_prompt
        return self.reply


class TestV3VisualReviewSafeguards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = PDFParserV3()
        cls.chunker = PaperChunkerV3()

    def test_a_2402_02998_page3_ambiguous_sum_flagged_and_withheld_from_llm(self):
        if not PDF_2402_02998.exists():
            self.skipTest(f"Missing {PDF_2402_02998}")
        pages = self.parser.parse(PDF_2402_02998, paper_id="2402.02998")
        chunks = self.chunker.create_chunks_from_pages("2402.02998", pages)

        p3_eqs = [
            c for c in chunks
            if c["type"] == "equation" and c["page"] == 3 and "L_{aux}" in c.get("latex", "")
        ]
        self.assertGreaterEqual(len(p3_eqs), 1)
        eq = p3_eqs[0]
        self.assertTrue(eq["requires_visual_review"])
        self.assertEqual(eq["evidence_review_status"], "requires_visual_review")

        llm = _StubLLM("The auxiliary loss sums over n and m [E1].")
        res = run_v3_grounded_qa("What is the auxiliary loss equation?", [eq], llm)
        self.assertEqual(llm.call_count, 0)
        self.assertEqual(res["safeguard_decision"], "abstained_no_eligible_evidence")
        self.assertEqual(res["eligible_evidence_ids"], [])
        self.assertEqual(len(res["withheld_for_visual_review"]), 1)
        self.assertEqual(res["withheld_for_visual_review"][0]["chunk_id"], eq["chunk_id"])
        self.assertTrue(res["post_safeguard_qa_response"]["insufficient_evidence"])
        self.assertEqual(res["post_safeguard_qa_response"]["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)

    def test_b_2305_13062_page5_false_table_preserves_source_content_and_retrievable(self):
        if not PDF_2305.exists():
            self.skipTest(f"Missing {PDF_2305}")
        pages = self.parser.parse(PDF_2305, paper_id="2305.13062")
        chunks = self.chunker.create_chunks_from_pages("2305.13062", pages)

        p5_tables = [c for c in chunks if c["type"] == "table" and c["page"] == 5]
        self.assertGreaterEqual(len(p5_tables), 1)
        box = next(t for t in p5_tables if "Antoine Salamin" in t["evidence_text"])
        self.assertEqual(box["evidence_review_status"], "requires_visual_review")
        self.assertIn("Intermediate Output", box["content"])
        self.assertIn("1983", box["content"])

        index = V3BM25Index(chunks)
        hits = index.retrieve("Antoine Salamin 1983 1989 Intermediate Output", top_k=5)
        hit_ids = [h["chunk_id"] for h in hits]
        self.assertIn(box["chunk_id"], hit_ids)
        matched = next(h for h in hits if h["chunk_id"] == box["chunk_id"])
        self.assertEqual(matched["evidence_review_status"], "requires_visual_review")

    def test_c_2111_08647_table1_clean_verified_evidence_usable(self):
        if not PDF_2111.exists():
            self.skipTest(f"Missing {PDF_2111}")
        pages = self.parser.parse(PDF_2111, paper_id="2111.08647")
        chunks = self.chunker.create_chunks_from_pages("2111.08647", pages)

        index = V3BM25Index(chunks)
        hits = index.retrieve("CIC IFLYTEK TNEWS Unlabeled 14790 Classes 118", top_k=5)
        t1_hit = next(
            (h for h in hits if h["type"] == "table" and h.get("table_number") == 1),
            None,
        )
        self.assertIsNotNone(t1_hit)
        self.assertEqual(t1_hit["evidence_review_status"], "verified")
        self.assertFalse(t1_hit["requires_visual_review"])

        llm = _StubLLM("CIC has 118 classes and 14790 unlabeled examples [E1].")
        res = run_v3_grounded_qa("How many classes and unlabeled examples does CIC have?", [t1_hit], llm)
        self.assertEqual(res["safeguard_decision"], "allowed")
        self.assertFalse(res["visual_review_blocked"])
        self.assertFalse(res["post_safeguard_qa_response"]["insufficient_evidence"])
        self.assertTrue(res["citation_verification"]["all_claims_supported"])

    def test_e_review_status_and_provenance_survive_end_to_end(self):
        if not PDF_2111.exists():
            self.skipTest(f"Missing {PDF_2111}")
        pages = self.parser.parse(PDF_2111, paper_id="2111.08647")
        chunks = self.chunker.create_chunks_from_pages("2111.08647", pages)

        cov = measure_v3_review_flag_coverage(chunks)
        self.assertEqual(cov["total_chunks"], len(chunks))
        self.assertGreater(cov["flagged_chunks"], 0)
        self.assertGreater(cov["verified_chunks"], 0)

        index = V3BM25Index(chunks)
        retrieved = index.retrieve("Noisy Delete Data Aug Label Aug Marco-F1", top_k=8)
        ctx = prepare_v3_generation_context(retrieved)
        self.assertEqual(len(ctx["retrieved_candidates"]), len(retrieved))
        self.assertEqual(
            len(ctx["supplied_to_llm_evidence"]) + len(ctx["withheld_for_visual_review"]),
            len(retrieved),
        )
        ev_map, blocks_txt = build_v3_evidence_context(retrieved)
        for eid, ev in ev_map.items():
            self.assertIn(ev["evidence_review_status"], {"verified", "visually_verified"})
            self.assertIn("source_bbox", ev)
            self.assertIn("extraction_method", ev)
            self.assertIn(f"Evidence Status: {ev['evidence_review_status']}", blocks_txt)

    def test_adv_a_citation_substitution_attack_blocked(self):
        flagged_eq = {
            "chunk_id": "2111_eq_flagged",
            "type": "equation",
            "paper_id": "2111.08647",
            "section": "methods",
            "subsection": None,
            "page": 4,
            "evidence_text": "Equation (9): MISLEADING_FORMULA = -999 * alpha",
            "extraction_method": "pymupdf_math_font_geometry",
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
            "source_bbox": [10.0, 20.0, 100.0, 40.0],
            "asset_path": "crops/eq9.png",
        }
        verified_text = {
            "chunk_id": "2111_txt_verified",
            "type": "text",
            "paper_id": "2111.08647",
            "section": "experiments",
            "subsection": None,
            "page": 5,
            "evidence_text": "We run all experiments 5 times and report the average Macro-F1 baseline of 72.78.",
            "extraction_method": "pymupdf_dict_line",
            "requires_visual_review": False,
            "evidence_review_status": "verified",
            "source_bbox": [10.0, 50.0, 200.0, 70.0],
            "asset_path": None,
        }
        # LLM tries to answer with the misleading -999 formula while citing [E1] (the verified text)
        llm = _StubLLM("The equation equals -999 * alpha [E1].")
        res = run_v3_grounded_qa("What is the formula?", [flagged_eq, verified_text], llm)

        self.assertNotIn("MISLEADING_FORMULA", llm.last_user_prompt)
        self.assertNotIn("-999", llm.last_user_prompt)
        self.assertEqual(res["eligible_evidence_ids"], ["E1"])
        self.assertEqual(res["supplied_to_llm_evidence"][0]["chunk_id"], "2111_txt_verified")
        self.assertEqual(res["withheld_for_visual_review"][0]["chunk_id"], "2111_eq_flagged")
        self.assertEqual(res["safeguard_decision"], "rejected_unsupported_claims")
        self.assertTrue(res["post_safeguard_qa_response"]["insufficient_evidence"])
        self.assertFalse(res["citation_verification"]["all_claims_supported"])

    def test_adv_b_mixed_retrieval_only_verified_table_reaches_generation(self):
        verified_table = {
            "chunk_id": "2111_tbl_1",
            "type": "table",
            "paper_id": "2111.08647",
            "section": "dataclue_overview",
            "subsection": None,
            "page": 3,
            "table_number": 1,
            "evidence_text": "Table 1\n\nColumns:\nCorpus | Classes | Unlabeled\n\nRows:\nCIC | 118 | 14790",
            "extraction_method": "pymupdf_find_tables_cell_clip",
            "requires_visual_review": False,
            "evidence_review_status": "verified",
            "source_bbox": [76.0, 75.0, 518.0, 144.0],
            "asset_path": None,
        }
        flagged_eq = {
            "chunk_id": "2111_eq_amb",
            "type": "equation",
            "paper_id": "2111.08647",
            "section": "methods",
            "subsection": None,
            "page": 4,
            "evidence_text": "Equation (2): AMBIGUOUS_SECRET_VALUE = 42.5",
            "extraction_method": "pymupdf_math_font_geometry",
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
            "source_bbox": [50.0, 100.0, 180.0, 130.0],
            "asset_path": "crops/eq2.png",
        }
        llm = _StubLLM("CIC has 118 classes and 14790 unlabeled examples [E1].")
        res = run_v3_grounded_qa("What are CIC counts?", [verified_table, flagged_eq], llm)

        self.assertEqual(len(res["retrieved_candidates"]), 2)
        self.assertEqual(len(res["supplied_to_llm_evidence"]), 1)
        self.assertEqual(res["supplied_to_llm_evidence"][0]["chunk_id"], "2111_tbl_1")
        self.assertEqual(len(res["withheld_for_visual_review"]), 1)
        self.assertEqual(res["withheld_for_visual_review"][0]["chunk_id"], "2111_eq_amb")
        self.assertNotIn("AMBIGUOUS_SECRET_VALUE", llm.last_user_prompt)
        self.assertEqual(res["safeguard_decision"], "allowed")
        self.assertFalse(res["post_safeguard_qa_response"]["insufficient_evidence"])

    def test_adv_c_flagged_only_retrieval_abstains_and_preserves_metadata(self):
        flagged_only = [
            {
                "chunk_id": "c_fig_1",
                "type": "figure",
                "paper_id": "2212.10535",
                "section": "methods",
                "subsection": None,
                "page": 6,
                "caption": "Figure 1: Taxonomy.",
                "evidence_text": "Figure 1: Taxonomy.",
                "extraction_method": "pymupdf_figure_caption",
                "requires_visual_review": True,
                "evidence_review_status": "requires_visual_review",
                "source_bbox": [40.0, 50.0, 400.0, 300.0],
                "asset_path": "crops/fig1.png",
            }
        ]
        llm = _StubLLM("Should never be called.")
        res = run_v3_grounded_qa("What is in Figure 1?", flagged_only, llm)

        self.assertEqual(llm.call_count, 0)
        self.assertEqual(len(res["retrieved_candidates"]), 1)
        self.assertEqual(res["supplied_to_llm_evidence"], [])
        self.assertEqual(res["eligible_evidence_ids"], [])
        self.assertEqual(len(res["withheld_for_visual_review"]), 1)
        self.assertEqual(res["withheld_for_visual_review"][0]["asset_path"], "crops/fig1.png")
        self.assertEqual(res["safeguard_decision"], "abstained_no_eligible_evidence")
        self.assertTrue(res["post_safeguard_qa_response"]["insufficient_evidence"])

    def test_adv_d_explicit_visual_verification_updates_structured_fields(self):
        flagged_eq = {
            "chunk_id": "2402.02998_v3_chunk_99",
            "type": "equation",
            "paper_id": "2402.02998",
            "section": "methods",
            "subsection": None,
            "page": 3,
            "equation_number": "2",
            "latex": r"\sum_{ni=1}^{n} L^{i}",
            "raw_text": "n X L i",
            "evidence_text": r"Equation (2): \sum_{ni=1}^{n} L^{i}",
            "content": r"Equation (2): \sum_{ni=1}^{n} L^{i}",
            "cleaned_text": r"Equation (2): \sum_{ni=1}^{n} L^{i}",
            "text": "Section: methods\n\nEquation (2): \\sum_{ni=1}^{n} L^{i}",
            "extraction_method": "pymupdf_math_font_geometry",
            "confidence": None,
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
            "source_bbox": [100.0, 200.0, 250.0, 230.0],
            "asset_path": "crops/eq2.png",
        }
        verified_eq = mark_chunk_visually_verified(
            flagged_eq,
            verified_latex=r"\sum_{i=1}^{n} L^{i}",
            reviewer_note="Confirmed i=1 lower limit on page 3 PDF.",
        )
        self.assertEqual(verified_eq["evidence_review_status"], "visually_verified")
        self.assertFalse(verified_eq["requires_visual_review"])
        self.assertEqual(verified_eq["latex"], r"\sum_{i=1}^{n} L^{i}")
        self.assertEqual(verified_eq["raw_text"], r"\sum_{i=1}^{n} L^{i}")
        self.assertIn(r"\sum_{i=1}^{n} L^{i}", verified_eq["evidence_text"])
        self.assertEqual(verified_eq["original_latex"], r"\sum_{ni=1}^{n} L^{i}")
        self.assertEqual(verified_eq["visual_reviewer_note"], "Confirmed i=1 lower limit on page 3 PDF.")

        llm = _StubLLM("Equation 2 computes the loss sum from 1 to n [E1].")
        res = run_v3_grounded_qa("What is Equation 2?", [verified_eq], llm)
        self.assertEqual(res["safeguard_decision"], "allowed")
        self.assertFalse(res["post_safeguard_qa_response"]["insufficient_evidence"])
        self.assertEqual(res["supplied_to_llm_evidence"][0]["evidence_review_status"], "visually_verified")

        # Table verification updates headers, rows, row_records, and rejects inconsistent partial updates
        flagged_tbl = {
            "chunk_id": "t_flag",
            "type": "table",
            "paper_id": "2111.08647",
            "section": "results",
            "subsection": None,
            "page": 5,
            "table_number": 3,
            "caption": "Table 3: Ablation",
            "headers": ["A", "B"],
            "rows": [["1", "2\n3"]],
            "row_records": None,
            "evidence_text": "old",
            "content": "old",
            "cleaned_text": "old",
            "text": "old",
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
        }
        with self.assertRaises(ValueError):
            mark_chunk_visually_verified(flagged_tbl, verified_content="partial only")
        verified_tbl = mark_chunk_visually_verified(
            flagged_tbl,
            verified_headers=["Method", "Score"],
            verified_rows=[["Baseline", "72.78"]],
            reviewer_note="Verified Table 3 row.",
        )
        self.assertEqual(verified_tbl["evidence_review_status"], "visually_verified")
        self.assertEqual(verified_tbl["row_records"], [{"Method": "Baseline", "Score": "72.78"}])
        self.assertIn("Baseline | 72.78", verified_tbl["evidence_text"])
        self.assertEqual(verified_tbl["original_headers"], ["A", "B"])

    def test_hardening_fail_closed_contradictory_and_invalid_review_metadata(self):
        def _make_chunk(cid, req_review, status):
            return {
                "chunk_id": cid,
                "type": "text",
                "paper_id": "2111.08647",
                "section": "methods",
                "subsection": None,
                "page": 4,
                "evidence_text": f"Text for {cid}.",
                "extraction_method": "pymupdf_dict_line",
                "requires_visual_review": req_review,
                "evidence_review_status": status,
                "source_bbox": [10.0, 10.0, 100.0, 20.0],
                "asset_path": None,
            }

        c_contra_1 = _make_chunk("c1", True, "verified")
        c_contra_2 = _make_chunk("c2", True, "visually_verified")
        c_contra_3 = _make_chunk("c3", False, "requires_visual_review")
        c_unknown = _make_chunk("c4", False, "approved_by_magic")
        c_valid_vis = _make_chunk("c5", False, "visually_verified")
        c_valid_auto = _make_chunk("c6", False, "verified")

        ctx = prepare_v3_generation_context([
            c_contra_1, c_contra_2, c_contra_3, c_unknown, c_valid_vis, c_valid_auto
        ])
        self.assertEqual(
            [s["chunk_id"] for s in ctx["supplied_to_llm_evidence"]],
            ["c5", "c6"],
        )
        withheld_by_id = {w["chunk_id"]: w for w in ctx["withheld_for_visual_review"]}
        self.assertEqual(set(withheld_by_id.keys()), {"c1", "c2", "c3", "c4"})

        # Original contradictory metadata is preserved verbatim alongside clear withheld_reason
        self.assertTrue(withheld_by_id["c1"]["requires_visual_review"])
        self.assertEqual(withheld_by_id["c1"]["evidence_review_status"], "verified")
        self.assertIn("contradictory_metadata", withheld_by_id["c1"]["withheld_reason"])

        self.assertTrue(withheld_by_id["c2"]["requires_visual_review"])
        self.assertEqual(withheld_by_id["c2"]["evidence_review_status"], "visually_verified")
        self.assertIn("contradictory_metadata", withheld_by_id["c2"]["withheld_reason"])

        self.assertFalse(withheld_by_id["c3"]["requires_visual_review"])
        self.assertEqual(withheld_by_id["c3"]["evidence_review_status"], "requires_visual_review")
        self.assertIn("contradictory_metadata", withheld_by_id["c3"]["withheld_reason"])

        self.assertEqual(withheld_by_id["c4"]["evidence_review_status"], "approved_by_magic")
        self.assertIn("invalid_or_missing_review_metadata", withheld_by_id["c4"]["withheld_reason"])

    def test_hardening_inconsistent_equation_and_table_corrections_rejected(self):
        eq = {
            "chunk_id": "eq_bad",
            "type": "equation",
            "paper_id": "2111.08647",
            "section": "methods",
            "subsection": None,
            "page": 4,
            "equation_number": "1",
            "latex": "a = b",
            "evidence_text": "Equation (1): a = b",
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
        }
        with self.assertRaises(ValueError):
            mark_chunk_visually_verified(
                eq,
                verified_latex=r"\sum_{i=0}^{k} p_i",
                verified_content="Equation (1): completely_different = 999",
            )

        # Consistent equation latex + content succeeds
        eq_ok = mark_chunk_visually_verified(
            eq,
            verified_latex=r"\sum_{i=0}^{k} p_i",
            verified_content=r"Equation (1): \sum_{i=0}^{k} p_i",
        )
        self.assertEqual(eq_ok["latex"], r"\sum_{i=0}^{k} p_i")

        tbl = {
            "chunk_id": "tbl_bad",
            "type": "table",
            "paper_id": "2111.08647",
            "section": "results",
            "subsection": None,
            "page": 5,
            "table_number": 3,
            "caption": "Table 3: Ablation",
            "headers": ["A", "B"],
            "rows": [["1", "2"]],
            "row_records": None,
            "evidence_text": "old",
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
        }
        # Contradictory verified_content rejected
        with self.assertRaises(ValueError):
            mark_chunk_visually_verified(
                tbl,
                verified_headers=["Method", "Score"],
                verified_rows=[["Baseline", "72.78"]],
                verified_content="Table 3: Ablation\n\nColumns:\nMethod | Score\n\nRows:\nBaseline | 99.99",
            )
        # Mismatched column count rejected
        with self.assertRaises(ValueError):
            mark_chunk_visually_verified(
                tbl,
                verified_headers=["Method", "Score"],
                verified_rows=[["Baseline"]],
            )

    def test_hardening_immutable_first_write_across_multiple_corrections_and_provenance(self):
        tbl_orig = {
            "chunk_id": "tbl_multi",
            "type": "table",
            "paper_id": "2111.08647",
            "section": "results",
            "subsection": None,
            "page": 5,
            "table_number": 3,
            "caption": "Table 3: Ablation",
            "headers": ["OrigH1", "OrigH2"],
            "rows": [["orig_1", "orig_2"]],
            "row_records": None,
            "evidence_text": "Original extracted table text",
            "requires_visual_review": True,
            "evidence_review_status": "requires_visual_review",
        }
        # First correction
        first_corr = mark_chunk_visually_verified(
            tbl_orig,
            verified_headers=["Method", "Score"],
            verified_rows=[["FirstPass", "70.00"]],
            reviewer_id="reviewer_a",
            reviewer_note="First visual pass",
            reviewed_source_ref={"page": 5, "bbox": [312, 280, 519, 373]},
        )
        # Second correction
        second_corr = mark_chunk_visually_verified(
            first_corr,
            verified_headers=["Method", "Macro-F1"],
            verified_rows=[["Baseline", "72.78"]],
            reviewer_id="reviewer_b",
            reviewer_note="Second visual pass",
            reviewed_source_ref={"page": 5, "bbox": [312, 280, 519, 373]},
        )

        # Original extraction fields still hold the FIRST uncorrected PDF extraction
        self.assertEqual(second_corr["original_extracted_content"], "Original extracted table text")
        self.assertEqual(second_corr["original_headers"], ["OrigH1", "OrigH2"])
        self.assertEqual(second_corr["original_rows"], [["orig_1", "orig_2"]])
        self.assertIsNone(second_corr["original_row_records"])

        # Latest fields hold the SECOND correction
        self.assertEqual(second_corr["headers"], ["Method", "Macro-F1"])
        self.assertEqual(second_corr["rows"], [["Baseline", "72.78"]])
        self.assertEqual(second_corr["row_records"], [{"Method": "Baseline", "Macro-F1": "72.78"}])
        self.assertEqual(second_corr["visual_review_provenance"]["reviewer_id"], "reviewer_b")
        self.assertEqual(second_corr["visual_review_provenance"]["reviewer_note"], "Second visual pass")

        # No fabricated reviewer identity/timestamp when omitted
        minimal_corr = mark_chunk_visually_verified(tbl_orig, verified_headers=["H1", "H2"], verified_rows=[["a", "b"]])
        self.assertNotIn("visual_review_provenance", minimal_corr)


if __name__ == "__main__":
    unittest.main()
