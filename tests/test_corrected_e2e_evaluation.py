import unittest

from debug.canonical_gold_evaluation import (
    evaluate_canonical_retrieval_at_cutoffs,
    evaluate_canonical_span_hit,
)
from debug.numerical_relationship_verifier import (
    parse_table_from_evidence_text,
    verify_numerical_and_structured_relationships,
)
from debug.structured_sidecar_retriever import (
    StructuredSidecarRetriever,
    count_formatted_context_tokens,
)


class TestCorrectedE2EEvaluation(unittest.TestCase):
    def test_canonical_span_hit_source_vs_eligible_and_ambiguity_bounds(self):
        chunk_lookup = {
            "p_v2_15": {"chunk_id": "p_v2_15", "layer": "v2_prose"},
            "p_v3_1_struct_3": {
                "chunk_id": "p_v3_1_struct_3",
                "layer": "structured",
                "requires_visual_review": True,
                "evidence_review_status": "requires_visual_review",
            },
            "p_v3_1_struct_ok": {
                "chunk_id": "p_v3_1_struct_ok",
                "layer": "structured",
                "requires_visual_review": False,
                "evidence_review_status": "verified",
            },
        }

        # Case 1: Dual representation (V2 prose + flagged V3.1 structured, like 2305.13062_q06)
        span_dual = {
            "v2_chunk_ids": ["p_v2_15"],
            "v3_1_prose_chunk_ids": [],
            "v3_1_structured_chunk_ids": ["p_v3_1_struct_3"],
            "requires_all_chunks": False,
            "ambiguous": False,
        }
        # Arm B retrieved p_v2_15 -> both source-level and eligible hit!
        hit_raw, _ = evaluate_canonical_span_hit(span_dual, {"p_v2_15"}, chunk_lookup, eligible_only=False)
        hit_elig, _ = evaluate_canonical_span_hit(span_dual, {"p_v2_15"}, chunk_lookup, eligible_only=True)
        self.assertTrue(hit_raw)
        self.assertTrue(hit_elig)

        # Case 2: Only flagged structured chunk retrieved -> source-level hit=True, eligible hit=False
        span_flagged_only = {
            "v2_chunk_ids": [],
            "v3_1_prose_chunk_ids": [],
            "v3_1_structured_chunk_ids": ["p_v3_1_struct_3"],
            "requires_all_chunks": False,
            "ambiguous": False,
        }
        self.assertTrue(evaluate_canonical_span_hit(span_flagged_only, {"p_v3_1_struct_3"}, chunk_lookup, eligible_only=False)[0])
        self.assertFalse(evaluate_canonical_span_hit(span_flagged_only, {"p_v3_1_struct_3"}, chunk_lookup, eligible_only=True)[0])

        # Case 3: Ambiguous span sensitivity bounds
        span_amb = {
            "v2_chunk_ids": ["p_v2_15", "p_v2_16"],
            "v3_1_prose_chunk_ids": [],
            "v3_1_structured_chunk_ids": [],
            "requires_all_chunks": False,
            "ambiguous": True,
        }
        chunk_lookup["p_v2_16"] = {"chunk_id": "p_v2_16", "layer": "v2_prose"}
        self.assertTrue(evaluate_canonical_span_hit(span_amb, {"p_v2_15"}, chunk_lookup, eligible_only=True, ambiguity_mode="best_case")[0])
        self.assertFalse(evaluate_canonical_span_hit(span_amb, {"p_v2_15"}, chunk_lookup, eligible_only=True, ambiguity_mode="worst_case")[0])

    def test_table_aware_numerical_relationship_verifier_catches_column_swap(self):
        table_ev = (
            "Table 1: Task description and statistics\n\n"
            "Columns:\n"
            "Corpus | Train | Dev | Test | Pub. Test | Pri. Test | Classes | Unlabeled\n\n"
            "Rows:\n"
            "CIC | 10000 | 2000 | 2000 | >=3000 | -- | 118 | 14790\n"
            "IFLYTEK | 12133 | 2599 | 2000 | >=3000 | -- | 119 | 10000"
        )
        parsed = parse_table_from_evidence_text(table_ev)
        self.assertIsNotNone(parsed)

        evidence_map = {
            "E1": {
                "chunk_id": "tbl_1",
                "paper_id": "2111.08647",
                "page": 3,
                "section": "datasets",
                "evidence_text": table_ev,
            }
        }
        chunk_lookup = {
            "tbl_1": {
                "chunk_id": "tbl_1",
                "type": "table",
                "table_number": "1",
                "headers": parsed["headers"],
                "rows": parsed["rows"],
                "evidence_review_status": "verified",
                "requires_visual_review": False,
            }
        }

        # Wrong column association: 14,790 is Unlabeled, NOT Classes!
        wrong = verify_numerical_and_structured_relationships(
            "In Table 1, CIC has 14,790 classes [E1].",
            evidence_map,
            chunk_lookup=chunk_lookup,
        )
        self.assertEqual(wrong["n_relationship_mismatches"], 1)
        self.assertEqual(wrong["n_relationship_validated"], 0)

        # Correct row + column association:
        right = verify_numerical_and_structured_relationships(
            "In Table 1, CIC has 118 classes and 14,790 unlabeled samples [E1].",
            evidence_map,
            chunk_lookup=chunk_lookup,
        )
        self.assertEqual(right["n_relationship_mismatches"], 0)
        self.assertEqual(right["n_relationship_validated"], 2)

    def test_equation_flagged_review_and_token_budget_matching(self):
        evidence_map = {
            "E1": {
                "chunk_id": "eq_1",
                "paper_id": "2402.02998",
                "page": 3,
                "section": "method",
                "evidence_text": "Equation (1): e_x = sum p_i^x log(p_i^x)",
            }
        }
        chunk_lookup = {
            "eq_1": {
                "chunk_id": "eq_1",
                "type": "equation",
                "equation_number": "1",
                "latex": "e_x = \\sum p_i^x \\log p_i^x",
                "requires_visual_review": True,
            }
        }
        res_eq = verify_numerical_and_structured_relationships("By Equation (1), e_x uses log [E1].", evidence_map, chunk_lookup)
        self.assertEqual(res_eq["n_equation_review_flagged"], 1)

        # Formatted context token matching in Arm C
        v2_chunks = [
            {"chunk_id": f"c{i}", "paper_id": "p", "page": 1, "section": "s", "evidence_text": "alpha beta gamma " * 5, "text": "alpha beta gamma " * 5}
            for i in range(4)
        ]
        v2_by_id = {c["chunk_id"]: c for c in v2_chunks}
        v2_ranking = [{"chunk_id": f"c{i}", "rank": i + 1, "score": 1.0} for i in range(4)]
        retriever = StructuredSidecarRetriever(primary_k=1, sidecar_pool_k=1, max_sidecar_chunks=1, max_context_words=500)
        target_tokens = count_formatted_context_tokens([
            {"evidence_id": "E1", **v2_chunks[0]},
            {"evidence_id": "E2", **v2_chunks[1]},
        ])
        res_c = retriever.retrieve_arm_c_matched_budget("q1", "p", v2_ranking, v2_by_id, target_budget_words=100, target_budget_tokens=target_tokens)
        self.assertLessEqual(res_c.total_context_tokens, target_tokens)
        self.assertEqual(len(res_c.selected_passages), 2)


if __name__ == "__main__":
    unittest.main()
