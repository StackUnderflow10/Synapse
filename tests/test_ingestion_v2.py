import unittest

from app.ingestion.chunker_v2 import PaperChunkerV2
from app.ingestion.section_parser_v2 import SectionParserV2


def _item(text: str, font_size: float = 10.0, bold: bool = False) -> dict:
    return {"text": text, "font_size": font_size, "bold": bold}


class TestSectionParserV2(unittest.TestCase):
    def setUp(self):
        self.parser = SectionParserV2()

    def test_title_starting_with_a_not_classified_as_appendix(self):
        pages = [
            {
                "page": 1,
                "content": [
                    _item("A Survey of Deep Learning for Mathematical Reasoning", font_size=14.0, bold=True),
                    _item("Pan Lu, Liang Qiu, Wenhao Yu, Sean Welleck, Kai-Wei Chang", font_size=10.0, bold=False),
                    _item("Abstract", font_size=12.0, bold=True),
                    _item("Survey abstract text.", font_size=10.0, bold=False),
                ],
            }
        ]
        sections = self.parser.organize(pages)
        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0]["section"], "front_matter")
        self.assertFalse(sections[0]["is_appendix"])
        self.assertIn("A Survey of Deep Learning for Mathematical Reasoning", sections[0]["content"])
        self.assertEqual(sections[1]["section"], "abstract")
        self.assertFalse(sections[1]["is_appendix"])

    def test_complete_three_level_hierarchy_and_return_to_parent(self):
        pages = [
            {
                "page": 4,
                "content": [
                    _item("5 Experiments", font_size=12.0, bold=True),
                    _item("Overview of experiments.", font_size=10.0, bold=False),
                    _item("5.2 Parameter Analysis", font_size=10.9, bold=True),
                    _item("Parameter overview.", font_size=10.0, bold=False),
                    _item("5.2.1 Parameter Settings", font_size=10.9, bold=True),
                    _item("1. This is an ordinary numbered paragraph explaining a step.", font_size=10.0, bold=False),
                    _item("Optimization trade-offs. Our focus in this paper is on bilevel loss.", font_size=10.0, bold=True),
                    _item("5.3 Ablation Study", font_size=10.9, bold=True),
                    _item("Ablation details.", font_size=10.0, bold=False),
                ],
            }
        ]
        sections = self.parser.organize(pages)
        self.assertEqual(len(sections), 4)

        self.assertEqual(sections[0]["hierarchy"], ["5 Experiments"])
        self.assertEqual(sections[1]["hierarchy"], ["5 Experiments", "5.2 Parameter Analysis"])
        self.assertEqual(
            sections[2]["hierarchy"],
            ["5 Experiments", "5.2 Parameter Analysis", "5.2.1 Parameter Settings"],
        )
        self.assertEqual(sections[2]["level"], 3)
        self.assertIn("1. This is an ordinary numbered paragraph", sections[2]["content"])
        self.assertIn("Optimization trade-offs.", sections[2]["content"])

        # Returning from level 3 to level 2 drops 5.2 and 5.2.1 while keeping 5 Experiments
        self.assertEqual(sections[3]["hierarchy"], ["5 Experiments", "5.3 Ablation Study"])
        self.assertEqual(sections[3]["level"], 2)

    def test_split_number_and_title_lines_merged(self):
        pages = [
            {
                "page": 4,
                "content": [
                    _item("4", font_size=12.0, bold=True),
                    _item("Baselines", font_size=12.0, bold=True),
                    _item("4.1", font_size=10.9, bold=True),
                    _item("Mislabeled Deletion (y)", font_size=10.9, bold=True),
                    _item("Body prose under 4.1.", font_size=10.0, bold=False),
                ],
            }
        ]
        sections = self.parser.organize(pages)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0]["section"], "baselines")
        self.assertEqual(sections[0]["subsection"], "4_1_mislabeled_deletion_y")
        self.assertEqual(sections[0]["hierarchy"], ["4 Baselines", "4.1 Mislabeled Deletion (y)"])

    def test_appendix_following_references_multi_level_and_post_appendix_section(self):
        pages = [
            {
                "page": 8,
                "content": [
                    _item("References", font_size=12.0, bold=True),
                    _item("Author A. 2022. Some paper.", font_size=10.0, bold=False),
                ],
            },
            {
                "page": 10,
                "content": [
                    _item("Appendix A", font_size=12.0, bold=True),
                    _item("First appendix body.", font_size=10.0, bold=False),
                    _item("A.1 Additional Experiments", font_size=10.9, bold=True),
                    _item("Additional experiment details.", font_size=10.0, bold=False),
                ],
            },
            {
                "page": 11,
                "content": [
                    _item("B Other Implementations", font_size=12.0, bold=True),
                    _item("Other implementation notes.", font_size=10.0, bold=False),
                    _item("6 Broader Impact", font_size=12.0, bold=True),
                    _item("Broader impact statement.", font_size=10.0, bold=False),
                ],
            },
        ]
        sections = self.parser.organize(pages)
        self.assertEqual(len(sections), 5)

        self.assertEqual(sections[0]["section"], "references")
        self.assertFalse(sections[0]["is_appendix"])
        self.assertEqual(sections[0]["hierarchy"], ["References"])

        # Appendix A after References must NOT inherit References as parent
        self.assertEqual(sections[1]["section"], "appendix")
        self.assertTrue(sections[1]["is_appendix"])
        self.assertEqual(sections[1]["subsection"], "appendix_a")
        self.assertEqual(sections[1]["hierarchy"], ["Appendix A"])

        # Nested A.1 keeps Appendix A as parent
        self.assertEqual(sections[2]["section"], "appendix")
        self.assertTrue(sections[2]["is_appendix"])
        self.assertEqual(sections[2]["subsection"], "a_1_additional_experiments")
        self.assertEqual(sections[2]["hierarchy"], ["Appendix A", "A.1 Additional Experiments"])

        # Lettered appendix B resets appendix top-level
        self.assertEqual(sections[3]["section"], "appendix")
        self.assertTrue(sections[3]["is_appendix"])
        self.assertEqual(sections[3]["subsection"], "b_other_implementations")
        self.assertEqual(sections[3]["hierarchy"], ["B Other Implementations"])

        # New top-level numbered section after appendix clears appendix state
        self.assertEqual(sections[4]["section"], "broader_impact")
        self.assertFalse(sections[4]["is_appendix"])
        self.assertEqual(sections[4]["hierarchy"], ["6 Broader Impact"])

    def test_nfkc_ligature_slug_equivalence_preserves_original_heading(self):
        plain = self.parser.detect_section_info(_item("4.3 Definition Augmentation", font_size=10.9, bold=True))
        ligature = self.parser.detect_section_info(_item("4.3 De\ufb01nition Augmentation", font_size=10.9, bold=True))

        self.assertIsNotNone(plain)
        self.assertIsNotNone(ligature)
        self.assertEqual(plain["subsection"], "4_3_definition_augmentation")
        self.assertEqual(ligature["subsection"], plain["subsection"])
        self.assertEqual(ligature["heading"], "4.3 De\ufb01nition Augmentation")


class TestPaperChunkerV2(unittest.TestCase):
    def test_subsection_boundaries_and_no_cross_boundary_overlap(self):
        sub1_words = " ".join(f"alpha{i}" for i in range(30))
        sub2_words = " ".join(f"beta{i}" for i in range(30))
        sections = [
            {
                "section": "baselines",
                "subsection": "4_1_mislabeled_deletion",
                "heading": "4.1 Mislabeled Deletion",
                "level": 2,
                "hierarchy": ["4 Baselines", "4.1 Mislabeled Deletion"],
                "is_appendix": False,
                "page": 3,
                "content": sub1_words,
            },
            {
                "section": "baselines",
                "subsection": "4_2_data_augmentation",
                "heading": "4.2 Data Augmentation",
                "level": 2,
                "hierarchy": ["4 Baselines", "4.2 Data Augmentation"],
                "is_appendix": False,
                "page": 4,
                "content": sub2_words,
            },
        ]
        chunker = PaperChunkerV2(chunk_size=20, chunk_overlap=5)
        chunks_a = chunker.create_chunks("test_paper", sections)
        chunks_b = chunker.create_chunks("test_paper", sections)

        self.assertEqual([c["chunk_id"] for c in chunks_a], [c["chunk_id"] for c in chunks_b])
        self.assertEqual(len({c["chunk_id"] for c in chunks_a}), len(chunks_a))
        self.assertEqual(len(chunks_a), 4)

        for c in chunks_a[:2]:
            self.assertEqual(c["subsection"], "4_1_mislabeled_deletion")
            self.assertEqual(c["page"], 3)
            self.assertNotIn("beta", c["evidence_text"])
        for c in chunks_a[2:]:
            self.assertEqual(c["subsection"], "4_2_data_augmentation")
            self.assertEqual(c["page"], 4)
            self.assertNotIn("alpha", c["evidence_text"])

        self.assertIn("alpha15", chunks_a[1]["evidence_text"])

    def test_exact_evidence_substring_whitespace_and_cleaning_isolation(self):
        raw_body = (
            "The  model   learns\n\nfrom  noisy   labels. "
            "<EOS> <pad> <pad> Figure 3: Attention map."
        )
        sections = [
            {
                "section": "appendix",
                "subsection": "a_1_visuals",
                "heading": "A.1 Visuals",
                "level": 2,
                "hierarchy": ["Appendix", "A.1 Visuals"],
                "is_appendix": True,
                "page": 10,
                "content": raw_body,
            }
        ]
        chunker = PaperChunkerV2(chunk_size=100, chunk_overlap=10)
        chunks = chunker.create_chunks("2212.10535", sections)
        self.assertEqual(len(chunks), 1)
        c = chunks[0]

        # Exact substring and offset fidelity
        self.assertEqual(raw_body[c["char_start"]:c["char_end"]], c["evidence_text"])
        self.assertEqual(c["evidence_text"], raw_body)
        self.assertIn("\n\n", c["evidence_text"])
        self.assertIn("  ", c["evidence_text"])
        self.assertIn("<EOS> <pad>", c["evidence_text"])

        # Retrieval cleaning does not alter canonical evidence_text
        self.assertNotIn("<EOS>", c["cleaned_text"])
        self.assertEqual(c["caption_markers"], ["Figure 3"])

    def test_invalid_chunk_config_raises(self):
        with self.assertRaises(ValueError):
            PaperChunkerV2(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            PaperChunkerV2(chunk_size=50, chunk_overlap=50)


if __name__ == "__main__":
    unittest.main()
