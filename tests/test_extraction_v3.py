import tempfile
import unittest
from pathlib import Path

from app.ingestion.chunker_v3 import PaperChunkerV3
from app.ingestion.pdf_parser_v3 import PDFParserV3

PDF_2111 = Path("debug/paper_preflight/pdfs/2111.08647v2.pdf")


class TestExtractionV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PDF_2111.exists():
            raise unittest.SkipTest(f"Missing test PDF: {PDF_2111}")
        cls.parser = PDFParserV3()
        cls.chunker = PaperChunkerV3()
        cls.pages = cls.parser.parse(PDF_2111, paper_id="2111.08647")
        cls.chunks = cls.chunker.create_chunks_from_pages("2111.08647", cls.pages)

    def test_a_table1_page3_preserves_columns_and_unlabeled_14790(self):
        p3_tables = [c for c in self.chunks if c["type"] == "table" and c["page"] == 3]
        self.assertGreaterEqual(len(p3_tables), 1)
        t1 = next(t for t in p3_tables if t.get("table_number") == 1)

        self.assertEqual(t1["page"], 3)
        self.assertIn("Columns:", t1["text"])
        self.assertIn("Rows:", t1["text"])
        self.assertIsNone(t1["confidence"])
        self.assertIsInstance(t1["source_bbox"], list)

        records_by_corpus = {r["Corpus"]: r for r in t1["row_records"]}
        self.assertEqual(records_by_corpus["CIC"]["Train"], "10000")
        self.assertEqual(records_by_corpus["CIC"]["Classes"], "118")
        self.assertEqual(records_by_corpus["CIC"]["Unlabeled"], "14790")
        self.assertNotEqual(records_by_corpus["CIC"]["Classes"], "14790")

        self.assertEqual(records_by_corpus["IFLYTEK"]["Train"], "12133")
        self.assertEqual(records_by_corpus["IFLYTEK"]["Classes"], "119")
        self.assertEqual(records_by_corpus["IFLYTEK"]["Unlabeled"], "10000")

        self.assertEqual(records_by_corpus["TNEWS"]["Train"], "53360")
        self.assertEqual(records_by_corpus["TNEWS"]["Classes"], "15")
        self.assertEqual(records_by_corpus["TNEWS"]["Unlabeled"], "10000")

    def test_b_equation1_page4_section4_1_preserves_math_structure_and_crop(self):
        """
        Visual inspection of 2111.08647v2.pdf page 4 confirms Equation (1) is
        typeset in the PDF as: e_x = \\sum_{i=0}^{k} p_x^i \\log p_x^i (1)
        (with x as subscript, origin.y=323.88, and i as superscript, origin.y=316.68,
        relative to p's baseline origin.y=321.19).
        """
        p4_eqs = [c for c in self.chunks if c["type"] == "equation" and c["page"] == 4]
        eq1 = next(e for e in p4_eqs if e.get("equation_number") == "1")

        self.assertEqual(eq1["page"], 4)
        self.assertTrue(eq1["subsection"].startswith("4_1_mislabeled_deletion"))
        latex = eq1["latex"]
        # Positive summation, no negative sign, no extra leading multiplier k
        self.assertNotIn("-", latex)
        self.assertIn(r"\sum_{i=0}^{k}", latex)
        self.assertRegex(latex, r"=\s*\\sum_\{i=0\}\^\{k\}")
        self.assertNotRegex(latex, r"=\s*k\s*\\sum")
        # Variable and probability sub/superscripts + log matching the PDF geometry
        self.assertIn("e_{x}", latex)
        self.assertIn(r"\log", latex)
        self.assertEqual(latex.count("p_{x}^{i}"), 2)
        self.assertNotIn("p^{i}_{x}", latex)
        self.assertIsInstance(eq1["source_bbox"], list)

        # Visual crop export works locally without external services
        with tempfile.TemporaryDirectory() as tmpdir:
            pages_with_assets = self.parser.parse(PDF_2111, paper_id="2111.08647", asset_dir=tmpdir)
            eq1_raw = next(e for e in pages_with_assets[3]["equations"] if e.get("equation_number") == "1")
            self.assertIsNotNone(eq1_raw["asset_path"])
            self.assertTrue(Path(eq1_raw["asset_path"]).exists())

    def test_script_geometry_adapts_to_local_baseline_not_hardcoded(self):
        # Synthetic spans where i is below p (subscript) and x is above p (superscript) -> p_{i}^{x}
        latex, _, req_rev = self.parser._reconstruct_equation_latex([
            {"text": "p", "font": "CMMI10", "size": 10.91, "origin": [100.0, 200.0], "bbox": [100.0, 192.0, 106.0, 203.0]},
            {"text": "i", "font": "CMMI8", "size": 7.97, "origin": [106.0, 203.0], "bbox": [106.0, 197.0, 109.0, 205.0]},
            {"text": "x", "font": "CMMI8", "size": 7.97, "origin": [106.0, 195.0], "bbox": [106.0, 189.0, 111.0, 197.0]},
        ])
        self.assertFalse(req_rev)
        self.assertEqual(latex, "p_{i}^{x}")

    def test_c_experimental_details_page5_section5_2_5_times(self):
        p5_text_chunks = [c for c in self.chunks if c["type"] == "text" and c["page"] == 5]
        matching = [
            c for c in p5_text_chunks
            if "We run all the experiments 5 times and report the average results." in c["evidence_text"]
        ]
        self.assertGreaterEqual(len(matching), 1)
        self.assertEqual(matching[0]["subsection"], "5_2_experiment_results")

    def test_d_determinism_provenance_and_ambiguous_math_fallback(self):
        chunks2 = self.chunker.create_chunks_from_pages("2111.08647", self.pages)
        self.assertEqual([c["chunk_id"] for c in self.chunks], [c["chunk_id"] for c in chunks2])

        required_keys = {
            "type", "paper_id", "page", "caption", "content",
            "extraction_method", "confidence", "requires_visual_review", "source_bbox",
        }
        for c in self.chunks:
            self.assertTrue(required_keys.issubset(c.keys()))

        # Figures are marked for visual review
        figs = [c for c in self.chunks if c["type"] == "figure"]
        self.assertGreater(len(figs), 0)
        for f in figs:
            self.assertTrue(f["requires_visual_review"])
            self.assertIsNotNone(f["figure_number"])

        # Unknown math glyph triggers requires_visual_review=True rather than silent guess
        latex, _, req_review = self.parser._reconstruct_equation_latex([
            {"text": "?", "font": "CMEX10", "size": 10.9, "bbox": [10.0, 10.0, 20.0, 20.0]},
            {"text": "x", "font": "CMMI10", "size": 10.9, "bbox": [22.0, 10.0, 28.0, 20.0]},
        ])
        self.assertTrue(req_review)
        self.assertIn("?", latex)

    def test_e_text_provenance_and_ambiguous_table_safeguards(self):
        # Text chunks preserve line source_bboxes, union source_bbox, and buffer offset scope
        text_chunks = [c for c in self.chunks if c["type"] == "text"]
        self.assertGreater(len(text_chunks), 0)
        for tc in text_chunks:
            self.assertEqual(tc["offset_scope"], "section_page_text_buffer")
            self.assertIsNone(tc["canonical_char_start"])
            self.assertIsNone(tc["canonical_char_end"])
            self.assertIsInstance(tc["source_bboxes"], list)
            self.assertGreater(len(tc["source_bboxes"]), 0)
            self.assertIsInstance(tc["source_bbox"], list)

        # Ambiguous merged table on page 5 sets requires_visual_review=True and row_records=None
        p5_tables = [c for c in self.chunks if c["type"] == "table" and c["page"] == 5]
        ambiguous_p5 = [t for t in p5_tables if t["requires_visual_review"]]
        self.assertGreater(len(ambiguous_p5), 0)
        for amb in ambiguous_p5:
            self.assertIsNone(amb["row_records"])
            self.assertGreater(len(amb["rows"]), 0)
            self.assertIsInstance(amb["source_bbox"], list)

    def test_f_prose_with_cmex_and_cross_column_equations_not_merged(self):
        class _FakePage:
            class rect:
                width = 595.0

        # Block 0: prose containing CMEX glyph -> must NOT be consumed as display equation
        # Block 1: left-column equation at y=[300,320]
        # Block 2: right-column equation at y=[300,320] -> must NOT merge with Block 1
        blocks = [
            {
                "bbox": [70.0, 100.0, 280.0, 120.0],
                "lines": [{
                    "bbox": [70.0, 100.0, 280.0, 120.0],
                    "spans": [
                        {"text": "This paragraph computes ", "font": "NimbusRomNo9L-Regu", "size": 10.9, "bbox": [70.0, 100.0, 180.0, 112.0]},
                        {"text": "X", "font": "CMEX10", "size": 10.9, "bbox": [182.0, 100.0, 195.0, 112.0]},
                        {"text": " over all samples.", "font": "NimbusRomNo9L-Regu", "size": 10.9, "bbox": [196.0, 100.0, 280.0, 112.0]},
                    ],
                }],
            },
            {
                "bbox": [100.0, 300.0, 200.0, 320.0],
                "lines": [{
                    "bbox": [100.0, 300.0, 200.0, 320.0],
                    "spans": [
                        {"text": "a", "font": "CMMI10", "size": 10.9, "bbox": [100.0, 300.0, 106.0, 311.0]},
                        {"text": "=", "font": "CMR10", "size": 10.9, "bbox": [110.0, 300.0, 118.0, 311.0]},
                        {"text": "b", "font": "CMMI10", "size": 10.9, "bbox": [122.0, 300.0, 128.0, 311.0]},
                    ],
                }],
            },
            {
                "bbox": [350.0, 300.0, 450.0, 320.0],
                "lines": [{
                    "bbox": [350.0, 300.0, 450.0, 320.0],
                    "spans": [
                        {"text": "c", "font": "CMMI10", "size": 10.9, "bbox": [350.0, 300.0, 356.0, 311.0]},
                        {"text": "=", "font": "CMR10", "size": 10.9, "bbox": [360.0, 300.0, 368.0, 311.0]},
                        {"text": "d", "font": "CMMI10", "size": 10.9, "bbox": [372.0, 300.0, 378.0, 311.0]},
                    ],
                }],
            },
        ]
        consumed: set[int] = set()
        eqs = self.parser._extract_equations_on_page(_FakePage(), 1, "test", blocks, consumed, None)
        self.assertNotIn(0, consumed)
        self.assertEqual(len(eqs), 2)
        self.assertIn("a", eqs[0]["latex"])
        self.assertNotIn("c", eqs[0]["latex"])
        self.assertIn("c", eqs[1]["latex"])


if __name__ == "__main__":
    unittest.main()
