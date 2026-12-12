import unittest

from debug.structured_sidecar_retriever import StructuredSidecarRetriever


class TestStructuredSidecarRetriever(unittest.TestCase):
    def setUp(self):
        self.v2_chunks = [
            {
                "chunk_id": f"p_v2_{i}",
                "paper_id": "p",
                "page": i + 1,
                "section": "sec",
                "subsection": None,
                "type": "text",
                "evidence_text": " ".join([f"word{i}"] * 10),
                "text": " ".join([f"word{i}"] * 10),
            }
            for i in range(5)
        ]
        self.v2_by_id = {c["chunk_id"]: c for c in self.v2_chunks}
        self.v2_ranking = [
            {"chunk_id": f"p_v2_{i}", "rank": i + 1, "score": 1.0 / (i + 1)}
            for i in range(5)
        ]

    def test_arm_b_withholds_flagged_sidecar_and_never_exposes_search_text(self):
        sidecar_chunks = [
            {
                "chunk_id": "p_s_flagged",
                "v3_chunk_id": "v3_0",
                "paper_id": "p",
                "page": 3,
                "section": "sec",
                "type": "equation",
                "layer": "structured",
                "requires_visual_review": True,
                "evidence_review_status": "requires_visual_review",
                "search_text": "SECRET_SEARCH_TEXT_FLAGGED",
                "evidence_text": "CORRUPTED_EQUATION_TEXT",
            },
            {
                "chunk_id": "p_s_contradictory",
                "v3_chunk_id": "v3_1",
                "paper_id": "p",
                "page": 3,
                "section": "sec",
                "type": "table",
                "layer": "structured",
                "requires_visual_review": True,
                "evidence_review_status": "verified",
                "search_text": "CONTRADICTORY_SEARCH",
                "evidence_text": "CONTRADICTORY_EVIDENCE",
            },
            {
                "chunk_id": "p_s_verified",
                "v3_chunk_id": "v3_2",
                "paper_id": "p",
                "page": 4,
                "section": "sec",
                "type": "table",
                "layer": "structured",
                "requires_visual_review": False,
                "evidence_review_status": "verified",
                "search_text": "ENRICHED_CONTEXT_SHOULD_NOT_LEAK\n\nTable 1: Clean",
                "evidence_text": "Table 1: Clean\nColumns: A | B\nRows:\n1 | 2",
            },
        ]
        sidecar_by_id = {c["chunk_id"]: c for c in sidecar_chunks}
        sidecar_ranking = [
            {"chunk_id": "p_s_flagged", "rank": 1, "score": 0.9},
            {"chunk_id": "p_s_contradictory", "rank": 2, "score": 0.8},
            {"chunk_id": "p_s_verified", "rank": 3, "score": 0.7},
        ]

        retriever = StructuredSidecarRetriever(primary_k=2, sidecar_pool_k=3, max_sidecar_chunks=2, max_context_words=100)
        res_b = retriever.retrieve_arm_b("q1", "p", self.v2_ranking, self.v2_by_id, sidecar_ranking, sidecar_by_id)

        # Two V2 primary + 1 eligible sidecar
        self.assertEqual(len(res_b.selected_passages), 3)
        self.assertEqual([p["chunk_id"] for p in res_b.selected_passages], ["p_v2_0", "p_v2_1", "p_s_verified"])

        # Flagged & contradictory candidates retained in diagnostics, withheld from generation
        self.assertEqual(len(res_b.withheld_sidecar_candidates), 2)
        withheld_ids = {w["chunk_id"] for w in res_b.withheld_sidecar_candidates}
        self.assertEqual(withheld_ids, {"p_s_flagged", "p_s_contradictory"})

        # search_text NEVER leaks into LLM passage text
        sidecar_p = res_b.selected_passages[2]
        self.assertNotIn("ENRICHED_CONTEXT_SHOULD_NOT_LEAK", sidecar_p["text"])
        self.assertEqual(sidecar_p["text"], sidecar_chunks[2]["evidence_text"])

    def test_budget_cap_and_arm_c_control(self):
        sidecar_chunks = [
            {
                "chunk_id": "p_s_ok",
                "paper_id": "p",
                "page": 4,
                "section": "sec",
                "type": "table",
                "layer": "structured",
                "requires_visual_review": False,
                "evidence_review_status": "visually_verified",
                "search_text": "search",
                "evidence_text": " ".join(["tbl"] * 10),
            }
        ]
        sidecar_by_id = {c["chunk_id"]: c for c in sidecar_chunks}
        sidecar_ranking = [{"chunk_id": "p_s_ok", "rank": 1, "score": 0.9}]

        retriever = StructuredSidecarRetriever(primary_k=2, sidecar_pool_k=2, max_sidecar_chunks=1, max_context_words=35)
        res_b = retriever.retrieve_arm_b("q1", "p", self.v2_ranking, self.v2_by_id, sidecar_ranking, sidecar_by_id)
        self.assertEqual(res_b.total_context_words, 30)  # 2*10 + 10

        res_c = retriever.retrieve_arm_c_matched_budget("q1", "p", self.v2_ranking, self.v2_by_id, res_b.total_context_words)
        self.assertEqual(res_c.total_context_words, 30)
        self.assertEqual([p["chunk_id"] for p in res_c.selected_passages], ["p_v2_0", "p_v2_1", "p_v2_2"])


if __name__ == "__main__":
    unittest.main()
