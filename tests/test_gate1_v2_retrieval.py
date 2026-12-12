import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.ingestion.chunker_v2 import PaperChunkerV2
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import evaluate_gate1_arm, parse_extracted_blocks
from debug.run_paper_scoped_gate1_v2 import (
    compare_v1_and_v2,
    evaluate_v2_arm,
    map_gold_span_to_v2_chunks,
    run_paper_scoped_v2_experiment,
    validate_v2_mappings,
    verify_v1_v2_identity,
)


class _DeterministicFakeModel:
    """Minimal deterministic SentenceTransformer stand-in for unit tests."""

    model_card_data = None
    max_seq_length = 512

    class _Tok:
        model_max_length = 512

    tokenizer = _Tok()

    def encode(self, texts, normalize_embeddings=True):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        vecs = []
        for t in items:
            low = t.lower()
            v = np.array(
                [
                    float(low.count("alpha") + 1),
                    float(low.count("beta") + 1),
                    float(low.count("gamma") + 1),
                    float(len(low) % 7 + 1),
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return vecs[0] if single else np.vstack(vecs)


class TestGate1V2Retrieval(unittest.TestCase):
    def _make_v2_chunks_from_blocks(self, paper_id: str, sections: list[dict], size=12, overlap=3):
        return PaperChunkerV2(chunk_size=size, chunk_overlap=overlap).create_chunks(paper_id, sections)

    def test_v2_gold_mapping_single_multi_overlap_and_boundary_fallback(self):
        ext_text = (
            "Section: methods | Page: 2\n"
            "Alpha zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen."
        )
        blocks = parse_extracted_blocks(ext_text)
        sections = [
            {
                "section": "methods",
                "subsection": "2_1_intro",
                "heading": "2.1 Intro",
                "level": 2,
                "hierarchy": ["2 Methods", "2.1 Intro"],
                "is_appendix": False,
                "page": 2,
                "content": ext_text.split("\n", 1)[1],
            }
        ]
        chunks = self._make_v2_chunks_from_blocks("p1", sections, size=8, overlap=3)
        self.assertGreaterEqual(len(chunks), 2)

        # Span inside overlap region (words 5..7: "four five six") matches multiple V2 chunks
        q_overlap = "four five six"
        s_ov = ext_text.index(q_overlap)
        m_ov = map_gold_span_to_v2_chunks(
            "p1", {"quote": q_overlap, "start": s_ov, "end": s_ov + len(q_overlap)}, blocks, chunks
        )
        self.assertEqual(m_ov["match_type"], "exact_normalized")
        self.assertEqual(len(m_ov["matched_chunk_ids"]), 2)

        # Long span straddling two chunks uses boundary_overlap fallback
        q_straddle = "one two three four five six seven eight nine ten eleven"
        s_st = ext_text.index(q_straddle)
        m_st = map_gold_span_to_v2_chunks(
            "p1", {"quote": q_straddle, "start": s_st, "end": s_st + len(q_straddle)}, blocks, chunks
        )
        self.assertEqual(m_st["match_type"], "boundary_overlap")
        self.assertEqual(m_st["matched_chunk_ids"], ["p1_v2_chunk_0", "p1_v2_chunk_1"])

    def test_missing_evidence_mapping_fails_loudly(self):
        questions = [
            {
                "id": "p1_q01",
                "paper_id": "p1",
                "answerable": True,
                "mapped_spans": [
                    {"quote": "missing text", "page": 1, "match_type": "unmapped", "matched_chunk_ids": []}
                ],
            }
        ]
        with self.assertRaises(RuntimeError):
            validate_v2_mappings(questions)

    def test_no_cross_paper_leakage_and_deterministic_rankings(self):
        p1_chunks = [
            {"chunk_id": "p1_v2_chunk_0", "paper_id": "p1", "section": "intro", "page": 1, "text": "alpha method"},
            {"chunk_id": "p1_v2_chunk_1", "paper_id": "p1", "section": "intro", "page": 1, "text": "beta baseline"},
        ]
        p2_chunks = [
            {"chunk_id": "p2_v2_chunk_0", "paper_id": "p2", "section": "intro", "page": 1, "text": "gamma target"},
        ]
        model = _DeterministicFakeModel()
        d1_a = DenseRetriever(p1_chunks, model=model).rank("alpha")
        d1_b = DenseRetriever(p1_chunks, model=model).rank("alpha")
        b1_a = BM25Retriever(p1_chunks).rank("alpha")
        b1_b = BM25Retriever(p1_chunks).rank("alpha")
        h1_a = HybridRRFRetriever(p1_chunks).fuse(d1_a, b1_a)
        h1_b = HybridRRFRetriever(p1_chunks).fuse(d1_b, b1_b)

        self.assertEqual(d1_a, d1_b)
        self.assertEqual(b1_a, b1_b)
        self.assertEqual(h1_a, h1_b)
        self.assertTrue(all(item["paper_id"] == "p1" for item in h1_a))
        self.assertNotIn("p2_v2_chunk_0", {item["chunk_id"] for item in h1_a})
        self.assertEqual(len(p2_chunks), 1)

    def test_metric_parity_per_span_semantics(self):
        # Question with 2 spans: span 1 matches {c0, c1}, span 2 matches {c2}.
        # Retrieving [c0, c2] must pass All-Gold Recall@2 even though c1 was not retrieved.
        questions = [
            {
                "id": "p1_q01",
                "paper_id": "p1",
                "question": "q?",
                "type": "multi_target",
                "answerable": True,
                "mapped_spans": [
                    {"matched_chunk_ids": ["p1_v2_chunk_0", "p1_v2_chunk_1"]},
                    {"matched_chunk_ids": ["p1_v2_chunk_2"]},
                ],
            }
        ]
        rankings = {
            "p1_q01": [
                {"chunk_id": "p1_v2_chunk_0", "score": 0.9},
                {"chunk_id": "p1_v2_chunk_2", "score": 0.8},
                {"chunk_id": "p1_v2_chunk_1", "score": 0.7},
            ]
        }
        ev = evaluate_gate1_arm(questions, rankings, cutoffs=(1, 3))
        row = ev["per_question"]["p1_q01"]
        self.assertEqual(row["cutoffs"]["@1"]["all_gold_hit"], 0.0)
        self.assertEqual(row["cutoffs"]["@3"]["all_gold_hit"], 1.0)
        self.assertEqual(row["all_gold_rank"], 2)

    def test_v1_v2_identity_checks_detect_mismatch(self):
        base_span = {"gold_role": "gold_direct", "quote": "exact quote", "start": 10, "end": 21}
        base_span_2 = {"gold_role": "gold_supporting", "quote": "support quote", "start": 30, "end": 43}
        v1 = {
            "gold_chunk_mappings": [
                {
                    "id": "p1_q01",
                    "paper_id": "p1",
                    "answerable": True,
                    "mapped_spans": [dict(base_span), dict(base_span_2)],
                }
            ],
            "evaluation": {"dense": {"per_question": {"p1_q01": {"type": "definition"}}}},
        }
        v1_src = {
            "p1_q01": {
                "id": "p1_q01",
                "paper_id": "p1",
                "question": "Original question?",
                "type": "definition",
                "answerable": True,
            }
        }
        # Reordered identical spans must pass
        v2_reordered = [
            {
                "id": "p1_q01",
                "paper_id": "p1",
                "question": "Original question?",
                "type": "definition",
                "answerable": True,
                "mapped_spans": [dict(base_span_2), dict(base_span)],
            }
        ]
        verify_v1_v2_identity(v1, v2_reordered, v1_paper_questions=v1_src)

        # 1) Altered question text
        bad_q = [dict(v2_reordered[0], question="Altered question?")]
        with self.assertRaises(ValueError):
            verify_v1_v2_identity(v1, bad_q, v1_paper_questions=v1_src)

        # 2) Altered gold quote
        bad_quote = [dict(v2_reordered[0], mapped_spans=[dict(base_span_2), dict(base_span, quote="wrong quote")])]
        with self.assertRaises(ValueError):
            verify_v1_v2_identity(v1, bad_quote, v1_paper_questions=v1_src)

        # 3) Altered gold span offset
        bad_off = [dict(v2_reordered[0], mapped_spans=[dict(base_span_2), dict(base_span, start=11)])]
        with self.assertRaises(ValueError):
            verify_v1_v2_identity(v1, bad_off, v1_paper_questions=v1_src)

        # 4) Altered gold evidence role
        bad_role = [
            dict(v2_reordered[0], mapped_spans=[dict(base_span_2), dict(base_span, gold_role="gold_supporting")])
        ]
        with self.assertRaises(ValueError):
            verify_v1_v2_identity(v1, bad_role, v1_paper_questions=v1_src)

        # 5) Altered paper ID
        bad_pid = [dict(v2_reordered[0], paper_id="p2")]
        with self.assertRaises(ValueError):
            verify_v1_v2_identity(v1, bad_pid, v1_paper_questions=v1_src)

    def test_boundary_overlap_requires_all_component_chunks(self):
        ext_text = (
            "Section: methods | Page: 2\n"
            "Alpha zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen."
        )
        blocks = parse_extracted_blocks(ext_text)
        sections = [
            {
                "section": "methods",
                "subsection": "2_1_intro",
                "heading": "2.1 Intro",
                "level": 2,
                "hierarchy": ["2 Methods", "2.1 Intro"],
                "is_appendix": False,
                "page": 2,
                "content": ext_text.split("\n", 1)[1],
            }
        ]
        chunks = self._make_v2_chunks_from_blocks("p1", sections, size=8, overlap=3)
        q_straddle = "one two three four five six seven eight nine ten eleven"
        s_st = ext_text.index(q_straddle)
        mapped = map_gold_span_to_v2_chunks(
            "p1", {"quote": q_straddle, "start": s_st, "end": s_st + len(q_straddle)}, blocks, chunks
        )
        self.assertEqual(mapped["match_type"], "boundary_overlap")
        self.assertTrue(mapped["requires_all_chunks"])
        self.assertEqual(mapped["matched_chunk_ids"], ["p1_v2_chunk_0", "p1_v2_chunk_1"])

        questions = [
            {
                "id": "p1_q01",
                "paper_id": "p1",
                "question": "q?",
                "type": "definition",
                "answerable": True,
                "mapped_spans": [mapped],
            }
        ]
        # Only chunk_0 in top-1 (and chunk_1 at rank 3): @1/@2 must NOT count as complete retrieval!
        rankings = {
            "p1_q01": [
                {"chunk_id": "p1_v2_chunk_0", "score": 0.9},
                {"chunk_id": "p1_v2_other", "score": 0.8},
                {"chunk_id": "p1_v2_chunk_1", "score": 0.7},
            ]
        }
        ev = evaluate_v2_arm(questions, rankings, cutoffs=(1, 2, 3))
        row = ev["per_question"]["p1_q01"]
        self.assertEqual(row["cutoffs"]["@1"]["all_gold_hit"], 0.0)
        self.assertEqual(row["cutoffs"]["@2"]["all_gold_hit"], 0.0)
        self.assertEqual(row["cutoffs"]["@3"]["all_gold_hit"], 1.0)
        self.assertEqual(row["all_gold_rank"], 3)

    def test_quote_ambiguity_detection_overlapping_vs_unrelated_sections(self):
        ext_text = (
            "Section: methods | Page: 2\n"
            "Repeated exact quote here. Alpha beta gamma delta epsilon zeta eta theta iota kappa."
        )
        blocks = parse_extracted_blocks(ext_text)
        # Case A: uniquely identifiable quote
        chunks_unique = self._make_v2_chunks_from_blocks(
            "p1",
            [{
                "section": "methods",
                "subsection": "2_1_intro",
                "heading": "2.1 Intro",
                "level": 2,
                "hierarchy": ["2 Methods", "2.1 Intro"],
                "is_appendix": False,
                "page": 2,
                "content": ext_text.split("\n", 1)[1],
            }],
            size=20,
            overlap=5,
        )
        s_u = ext_text.index("Repeated exact quote here.")
        m_u = map_gold_span_to_v2_chunks(
            "p1", {"quote": "Repeated exact quote here.", "start": s_u, "end": s_u + 26}, blocks, chunks_unique
        )
        self.assertEqual(m_u["match_type"], "exact_normalized")
        self.assertFalse(m_u["ambiguous"])
        self.assertEqual(len(m_u["matched_chunk_ids"]), 1)

        # Case B: duplicated in two unrelated sections on the same page -> must fail loudly
        chunks_ambig = [
            {
                "chunk_id": "p1_v2_chunk_0",
                "paper_id": "p1",
                "section": "methods",
                "subsection": "2_1_a",
                "page": 2,
                "char_start": 0,
                "char_end": 30,
                "evidence_text": "Repeated exact quote here.",
            },
            {
                "chunk_id": "p1_v2_chunk_1",
                "paper_id": "p1",
                "section": "experiments",
                "subsection": "5_1_b",
                "page": 2,
                "char_start": 0,
                "char_end": 30,
                "evidence_text": "Repeated exact quote here.",
            },
        ]
        m_amb = map_gold_span_to_v2_chunks(
            "p1", {"quote": "Repeated exact quote here.", "start": s_u, "end": s_u + 26}, blocks, chunks_ambig
        )
        self.assertEqual(m_amb["match_type"], "ambiguous")
        self.assertTrue(m_amb["ambiguous"])
        with self.assertRaises(RuntimeError):
            validate_v2_mappings([{
                "id": "p1_q01",
                "paper_id": "p1",
                "answerable": True,
                "mapped_spans": [m_amb],
            }])

        # Case C: same quote appearing twice at different positions inside overlapping chunks
        # without 1-to-1 source-offset disambiguation -> must be flagged ambiguous
        chunks_twice_no_disambig = self._make_v2_chunks_from_blocks(
            "p1",
            [{
                "section": "methods",
                "subsection": "2_1_intro",
                "heading": "2.1 Intro",
                "level": 2,
                "hierarchy": ["2 Methods", "2.1 Intro"],
                "is_appendix": False,
                "page": 2,
                "content": (
                    "Repeated exact quote here. Alpha beta gamma delta epsilon "
                    "Repeated exact quote here. Zeta eta theta iota kappa."
                ),
            }],
            size=10,
            overlap=4,
        )
        m_twice = map_gold_span_to_v2_chunks(
            "p1", {"quote": "Repeated exact quote here.", "start": s_u, "end": s_u + 26}, blocks, chunks_twice_no_disambig
        )
        self.assertEqual(m_twice["match_type"], "ambiguous")
        self.assertTrue(m_twice["ambiguous"])
        with self.assertRaises(RuntimeError):
            validate_v2_mappings([{
                "id": "p1_q01",
                "paper_id": "p1",
                "answerable": True,
                "mapped_spans": [m_twice],
            }])

        # Case D: same quote appearing twice in both ext_text and V2 -> source offset uniquely selects occurrence #2
        ext_twice = (
            "Section: methods | Page: 2\n"
            "Repeated exact quote here. Alpha beta gamma delta epsilon "
            "Repeated exact quote here. Zeta eta theta iota kappa."
        )
        blocks_twice = parse_extracted_blocks(ext_twice)
        second_pos = ext_twice.rfind("Repeated exact quote here.")
        m_disambig = map_gold_span_to_v2_chunks(
            "p1",
            {"quote": "Repeated exact quote here.", "start": second_pos, "end": second_pos + 26},
            blocks_twice,
            chunks_twice_no_disambig,
        )
        self.assertEqual(m_disambig["match_type"], "exact_normalized")
        self.assertFalse(m_disambig["ambiguous"])
        self.assertEqual(m_disambig["matched_chunk_ids"], ["p1_v2_chunk_1"])

    def test_v1_source_identity_fails_closed_on_missing_file_or_incomplete_coverage(self):
        v1_missing_file = {
            "run_metadata": {"paper_json_paths": ["does_not_exist_12345.json"]},
            "gold_chunk_mappings": [{"id": "p1_q01", "paper_id": "p1", "answerable": True, "mapped_spans": []}],
            "evaluation": {"dense": {"per_question": {"p1_q01": {"type": "definition"}}}},
        }
        qs = [{"id": "p1_q01", "paper_id": "p1", "question": "Q?", "type": "definition", "answerable": True, "mapped_spans": []}]
        with self.assertRaises(FileNotFoundError):
            verify_v1_v2_identity(v1_missing_file, qs)

        v1_empty_src = {
            "gold_chunk_mappings": [{"id": "p1_q01", "paper_id": "p1", "answerable": True, "mapped_spans": []}],
            "evaluation": {"dense": {"per_question": {"p1_q01": {"type": "definition"}}}},
        }
        with self.assertRaises(ValueError):
            verify_v1_v2_identity(v1_empty_src, qs, v1_paper_questions={})

    def test_bootstrap_result_schema_keys(self):
        tmp_dir = tempfile.mkdtemp(prefix="synapse_bs_schema_")
        try:
            pj_path = Path(tmp_dir) / "p1.json"
            pj_path.write_text(
                json.dumps({
                    "paper_id": "p1",
                    "questions": [{"id": "p1_q01", "question": "Q?", "type": "definition", "answerable": True}],
                }),
                encoding="utf-8",
            )
            v1_pq = {
                "p1_q01": {
                    "type": "definition",
                    "answerable": True,
                    "all_gold_rank": 1,
                    "cutoffs": {"@5": {"all_gold_hit": 1.0}, "@8": {"all_gold_hit": 1.0}, "@10": {"all_gold_hit": 1.0}},
                }
            }
            v2_pq = {
                "p1_q01": {
                    "type": "definition",
                    "answerable": True,
                    "all_gold_rank": 1,
                    "cutoffs": {"@5": {"all_gold_hit": 1.0}, "@8": {"all_gold_hit": 1.0}, "@10": {"all_gold_hit": 1.0}},
                }
            }
            agg = {"all_gold_recall": {"@5": 1.0, "@8": 1.0}, "all_gold_mrr": 1.0}
            v1 = {
                "run_metadata": {"paper_json_paths": [str(pj_path)]},
                "gold_chunk_mappings": [{"id": "p1_q01", "paper_id": "p1", "answerable": True, "mapped_spans": []}],
                "evaluation": {arm: {"aggregate": agg, "per_question": v1_pq} for arm in ("dense", "bm25", "hybrid_rrf")},
            }
            v2 = {
                "evaluation": {arm: {"aggregate": agg, "per_question": v2_pq} for arm in ("dense", "bm25", "hybrid_rrf")},
                "by_paper": {},
                "by_type": {},
            }
            qs = [{"id": "p1_q01", "paper_id": "p1", "question": "Q?", "type": "definition", "answerable": True, "mapped_spans": []}]
            comp = compare_v1_and_v2(v1, v2, qs)
            expected_keys = {
                "v1_recall",
                "v2_recall",
                "difference",
                "ci_lower",
                "ci_upper",
                "n_paired_questions",
                "n_resamples",
                "seed",
                "ci_method",
            }
            for bs in comp["exploratory_paired_bootstrap"].values():
                self.assertEqual(set(bs.keys()), expected_keys)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_output_overwrite_protection(self):
        tmp_dir = tempfile.mkdtemp(prefix="synapse_v2_overwrite_")
        try:
            existing = Path(tmp_dir) / "existing_out"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                run_paper_scoped_v2_experiment(out_dir=existing)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
