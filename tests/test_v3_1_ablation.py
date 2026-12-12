import unittest
from pathlib import Path

from app.ingestion.chunker_v3_1 import PaperChunkerV3_1
from app.ingestion.pdf_parser_v3 import PDFParserV3
from app.ingestion.chunker_v3 import PaperChunkerV3
from benchmark.retrieval.metrics import parse_extracted_blocks
from benchmark.text_integrity import read_canonical_text
from debug.run_paper_scoped_v3_1_ablation import (
    evaluate_standardized,
    map_gold_span_strict,
    map_v3_1_gold_span,
)

PDF_2111 = Path("debug/paper_preflight/pdfs/2111.08647v2.pdf")
PDF_2212 = Path("debug/paper_preflight/pdfs/2212.10535v2.pdf")


class TestV31Ablation(unittest.TestCase):
    def test_v3_1_preserves_prose_layer_and_separates_search_vs_evidence_text(self):
        if not PDF_2111.exists():
            self.skipTest(f"Missing {PDF_2111}")
        c_plain = PaperChunkerV3_1(enrich_structured_search_text=False).build_chunks("2111.08647", PDF_2111)
        c_enr = PaperChunkerV3_1(enrich_structured_search_text=True).build_chunks("2111.08647", PDF_2111)

        prose_plain = [c for c in c_plain if c["layer"] == "prose"]
        struct_plain = [c for c in c_plain if c["layer"] == "structured"]
        struct_enr = [c for c in c_enr if c["layer"] == "structured"]

        self.assertGreater(len(prose_plain), 0)
        self.assertGreater(len(struct_plain), 0)
        self.assertEqual(len(struct_plain), len(struct_enr))

        # Evidence text unchanged between C and D; enriched search_text includes context/caption
        for sp, se in zip(struct_plain, struct_enr):
            self.assertEqual(sp["evidence_text"], se["evidence_text"])
            self.assertIn("evidence_review_status", se)
            self.assertIn("parent_prose_chunk_ids", se)
            if se.get("parent_prose_chunk_ids"):
                self.assertIn("Context:", se["search_text"])

    def test_adjudication_2212_10535_q07_and_ambiguity_flagging(self):
        if not PDF_2212.exists():
            self.skipTest(f"Missing {PDF_2212}")
        pages = PDFParserV3().parse(PDF_2212, paper_id="2212.10535")
        chunks = PaperChunkerV3().create_chunks_from_pages("2212.10535", pages)
        blocks = parse_extracted_blocks(read_canonical_text("benchmark/extracted/2212.10535.txt"))
        span = {"quote": "Paper Backbone Task", "start": 20998, "end": 21017}
        mapped = map_gold_span_strict(
            "2212.10535",
            span,
            blocks,
            chunks,
            question_text="According to Table 3, which pre-trained backbones are fine-tuned?",
        )
        self.assertFalse(mapped["ambiguous"])
        self.assertEqual(mapped["matched_chunk_ids"], ["2212.10535_v3_chunk_20"])

        # Synthetic multi-chunk exact match without requires_all_chunks must set ambiguous=True
        fake_chunks = [
            {"chunk_id": "c1", "paper_id": "p", "page": 1, "type": "text", "evidence_text": "dup quote"},
            {"chunk_id": "c2", "paper_id": "p", "page": 1, "type": "text", "evidence_text": "dup quote"},
        ]
        fake_blocks = [{"section": "s", "page": 1, "body_start": 0, "body_end": 50}]
        amb = map_gold_span_strict("p", {"quote": "dup quote", "start": 0, "end": 9}, fake_blocks, fake_chunks)
        self.assertTrue(amb["ambiguous"])
        self.assertEqual(amb["matched_chunk_ids"], ["c1", "c2"])

    def test_standardized_mrr_retains_raw_rank_positions_for_eligible(self):
        qs = [{
            "id": "q1",
            "answerable": True,
            "mapped_spans": [{"matched_chunk_ids": ["c2"], "requires_all_chunks": False}],
        }]
        rankings = {"q1": [{"chunk_id": "c1", "rank": 1}, {"chunk_id": "c2", "rank": 2}]}
        chunks_by_id = {
            "c1": {"chunk_id": "c1", "requires_visual_review": True, "evidence_review_status": "requires_visual_review"},
            "c2": {"chunk_id": "c2", "requires_visual_review": False, "evidence_review_status": "verified"},
        }
        res_elig = evaluate_standardized(qs, rankings, chunks_by_id, eligible_only=True)
        # c2 is at raw rank 2 -> MRR must be 0.5 (NOT promoted to 1.0)
        self.assertEqual(res_elig["by_cutoff"]["5"]["mrr_first_gold"], 0.5)

    def test_map_v3_1_gold_span_strict_structured_no_prose_fallback(self):
        v3_1_chunks = [
            {
                "chunk_id": "p_v3_1_prose_0",
                "v2_chunk_id": "p_v2_0",
                "layer": "prose",
                "type": "text",
                "page": 3,
                "evidence_review_status": "verified",
                "requires_visual_review": False,
                "source_bbox": None,
            },
            {
                "chunk_id": "p_v3_1_struct_0",
                "v3_chunk_id": "p_v3_struct_0",
                "layer": "structured",
                "type": "table",
                "page": 3,
                "evidence_review_status": "verified",
                "requires_visual_review": False,
                "source_bbox": [0, 0, 10, 10],
            },
            {
                "chunk_id": "p_v3_1_struct_1",
                "v3_chunk_id": "p_v3_struct_1",
                "layer": "structured",
                "type": "table",
                "page": 3,
                "evidence_review_status": "verified",
                "requires_visual_review": False,
                "source_bbox": [0, 20, 10, 30],
            },
        ]
        # 1. Missing structured child must NOT fall back to V2 prose
        missing = map_v3_1_gold_span(
            "p",
            {"quote": "Table 1", "start": 0, "end": 7},
            [],
            v3_1_chunks,
            v3_mapped_span={
                "evidence_type": "table",
                "matched_chunk_ids": ["p_v3_missing"],
                "mapping_method": "table_number_grid_match",
                "requires_all_chunks": False,
            },
            v2_mapped_span={"matched_chunk_ids": ["p_v2_0"], "match_type": "exact"},
        )
        self.assertEqual(missing["matched_chunk_ids"], [])
        self.assertEqual(missing["mapping_method"], "v3_1_structured_missing:unmapped")
        self.assertEqual(missing["unmapped_reason"], "missing_structured_child")

        # 2. Ambiguous structured mapping (2 matched without requires_all_chunks)
        amb = map_v3_1_gold_span(
            "p",
            {"quote": "Table", "start": 0, "end": 5},
            [],
            v3_1_chunks,
            v3_mapped_span={
                "evidence_type": "table",
                "matched_chunk_ids": ["p_v3_struct_0", "p_v3_struct_1"],
                "mapping_method": "table_grid_page_match",
                "requires_all_chunks": False,
            },
            v2_mapped_span={"matched_chunk_ids": ["p_v2_0"], "match_type": "exact"},
        )
        self.assertTrue(amb["ambiguous"])
        self.assertEqual(amb["matched_chunk_ids"], ["p_v3_1_struct_0", "p_v3_1_struct_1"])

        # 3. Mixed evidence maps explicitly via prose layer
        mixed = map_v3_1_gold_span(
            "p",
            {"quote": "mixed quote", "start": 0, "end": 11},
            [],
            v3_1_chunks,
            v3_mapped_span={"evidence_type": "mixed", "matched_chunk_ids": [], "mapping_method": "cross_element_token_match"},
            v2_mapped_span={"matched_chunk_ids": ["p_v2_0"], "match_type": "exact_normalized", "requires_all_chunks": True},
        )
        self.assertEqual(mixed["matched_chunk_ids"], ["p_v3_1_prose_0"])
        self.assertEqual(mixed["mapping_method"], "v3_1_mixed_prose:exact_normalized")
        self.assertTrue(mixed["requires_all_chunks"])
        self.assertEqual(mixed["required_chunk_ids"], ["p_v3_1_prose_0"])

        # 4. Ordinary prose mapping
        prose = map_v3_1_gold_span(
            "p",
            {"quote": "prose quote", "start": 0, "end": 11},
            [],
            v3_1_chunks,
            v3_mapped_span={"evidence_type": "text", "matched_chunk_ids": [], "mapping_method": "exact_text"},
            v2_mapped_span={"matched_chunk_ids": ["p_v2_0"], "match_type": "exact_normalized"},
        )
        self.assertEqual(prose["matched_chunk_ids"], ["p_v3_1_prose_0"])
        self.assertEqual(prose["mapping_method"], "v3_1_prose:exact_normalized")

    def test_parent_child_bidirectional_consistency_and_neighbor_selection(self):
        if not PDF_2111.exists():
            self.skipTest(f"Missing {PDF_2111}")
        chunks = PaperChunkerV3_1(enrich_structured_search_text=True).build_chunks("2111.08647", PDF_2111)
        by_id = {c["chunk_id"]: c for c in chunks}
        for c in chunks:
            if c["layer"] == "structured":
                self.assertIn("parent_link_method", c)
                self.assertIn("context_parent_chunk_ids", c)
                self.assertIn("verification_scope", c)
                for pid in c["parent_prose_chunk_ids"]:
                    self.assertIn(c["chunk_id"], by_id[pid]["child_structured_chunk_ids"])
            else:
                self.assertEqual(c["verification_scope"], "automated_prose_extraction")
                for cid in c["child_structured_chunk_ids"]:
                    self.assertIn(c["chunk_id"], by_id[cid]["parent_prose_chunk_ids"])

        # Verify _select_neighbor_parents prefers explicit element reference
        sc = {"type": "table", "table_number": "1"}
        parents = [
            {"chunk_id": "p0", "cleaned_text": "Unrelated introductory prose."},
            {"chunk_id": "p1", "cleaned_text": "As shown in Table 1, accuracy improves."},
            {"chunk_id": "p2", "cleaned_text": "Further discussion follows."},
        ]
        selected = PaperChunkerV3_1._select_neighbor_parents(sc, parents)
        self.assertEqual([p["chunk_id"] for p in selected], ["p1"])


if __name__ == "__main__":
    unittest.main()
