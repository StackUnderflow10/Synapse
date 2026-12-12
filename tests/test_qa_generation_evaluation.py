import unittest

from app.generation.llm import LLMServiceError
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from debug.audit_qa_prompt_ablation import (
    build_human_review_queue,
    classify_audited_transition,
    classify_semantic_output_kind,
    recompute_arm_with_audit_v2,
)
from debug.qa_citation_verifier import verify_qa_response
from debug.run_qa_generation_eval import build_qa_response_from_llm, build_qa_trace_from_llm
from debug.run_qa_prompt_ablation import (
    QA_SYSTEM_PROMPT_v2,
    _summarize_arm,
    build_ablation_comparison,
    classify_outcome_transition,
)


class _StubLLM:
    model = "stub-llm"
    options = {"temperature": 0.1, "seed": 42}

    def __init__(self, output: str | Exception):
        self._output = output

    def generate(self, system_prompt, user_prompt, options=None):
        if isinstance(self._output, Exception):
            raise self._output
        return self._output


def _sample_passages():
    return [
        {
            "chunk_id": "2402.01149_v2_chunk_0",
            "paper_id": "2402.01149",
            "section": "introduction",
            "subsection": None,
            "page": 1,
            "evidence_text": "Scale disequilibrium is caused by bilinear upsampling across parallel branches.",
        },
        {
            "chunk_id": "2402.01149_v2_chunk_5",
            "paper_id": "2402.01149",
            "section": "results",
            "subsection": "4_1_multi_stage",
            "page": 8,
            "evidence_text": "With ConvNeXt-B on ADE20K, ScaleEqualizer improves mIoU by +0.308 points.",
        },
    ]


def _sample_canonical():
    return {
        "2402.01149": (
            "Section: introduction | Page: 1\n"
            "Scale disequilibrium is caused by bilinear upsampling across parallel branches.\n\n"
            "Section: results | Page: 8\n"
            "With ConvNeXt-B on ADE20K, ScaleEqualizer improves mIoU by +0.308 points."
        )
    }


class TestQAGenerationAndCitationVerification(unittest.TestCase):
    def test_correct_answer_generation_and_verification(self):
        llm = _StubLLM("Scale disequilibrium is caused by bilinear upsampling [E1].")
        resp, ev_map, err = build_qa_response_from_llm("Why does scale disequilibrium occur?", _sample_passages(), llm)
        self.assertIsNone(err)
        self.assertFalse(resp["insufficient_evidence"])
        self.assertEqual(len(resp["citations"]), 1)

        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertTrue(ver["schema_valid"])
        self.assertTrue(ver["all_claims_supported"])
        self.assertEqual(ver["n_supported_claims"], 1)
        self.assertEqual(ver["n_unsupported_claims"], 0)

    def test_unsupported_claim_and_unsupported_number_detected(self):
        passages = _sample_passages()
        llm = _StubLLM("ScaleEqualizer improves mIoU by +99.9 points on ADE20K [E2].")
        resp, ev_map, _ = build_qa_response_from_llm("What mIoU gain?", passages, llm)
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertFalse(ver["all_claims_supported"])
        self.assertEqual(ver["n_unsupported_claims"], 1)
        self.assertTrue(any("unsupported_number:+99.9" in r for r in ver["claims"][0]["failure_reasons"]))

    def test_missing_evidence_and_llm_error_abstain_cleanly(self):
        llm_err = _StubLLM(LLMServiceError("Ollama unreachable"))
        resp, ev_map, err = build_qa_response_from_llm("Any question?", _sample_passages(), llm_err)
        self.assertIsNotNone(err)
        self.assertTrue(resp["insufficient_evidence"])
        self.assertEqual(resp["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertTrue(ver["schema_valid"])
        self.assertTrue(ver["insufficient_evidence"])

    def test_unanswerable_question_abstention(self):
        llm = _StubLLM(INSUFFICIENT_EVIDENCE_RESPONSE)
        resp, ev_map, err = build_qa_response_from_llm("What is Swin-L training time?", _sample_passages(), llm)
        self.assertIsNone(err)
        self.assertTrue(resp["insufficient_evidence"])
        self.assertEqual(resp["citations"], [])
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertEqual(ver["verification_status"], "not_applicable")
        self.assertIsNone(ver["all_claims_supported"])
        self.assertEqual(ver["n_unsupported_claims"], 0)

    def test_invalid_or_fabricated_evidence_id_rejected(self):
        llm = _StubLLM("Scale disequilibrium is caused by bilinear upsampling [E9].")
        resp, _, _ = build_qa_response_from_llm("Why?", _sample_passages(), llm)
        self.assertTrue(resp["insufficient_evidence"])
        self.assertIn("Unknown evidence reference [E9].", resp["citation_errors"])

    def test_quote_verification_catches_fabricated_quote(self):
        passages = _sample_passages()
        llm_bad = _StubLLM('The authors state "this quote does not exist anywhere" [E1].')
        resp_bad, ev_map, _ = build_qa_response_from_llm("What do they state?", passages, llm_bad)
        ver_bad = verify_qa_response(resp_bad, ev_map, _sample_canonical())
        self.assertEqual(ver_bad["n_fabricated_quotes"], 1)
        self.assertFalse(ver_bad["all_claims_supported"])

        llm_good = _StubLLM('The paper states "Scale disequilibrium is caused by bilinear upsampling" [E1].')
        resp_good, ev_map2, _ = build_qa_response_from_llm("What do they state?", passages, llm_good)
        ver_good = verify_qa_response(resp_good, ev_map2, _sample_canonical())
        self.assertEqual(ver_good["n_fabricated_quotes"], 0)
        self.assertTrue(ver_good["all_claims_supported"])

    def test_incorrect_page_or_paper_attribution_flagged(self):
        passages = _sample_passages()
        llm = _StubLLM("Scale disequilibrium is caused by bilinear upsampling [E1].")
        resp, ev_map, _ = build_qa_response_from_llm("Why?", passages, llm)
        # Corrupt page and paper_id in Citation
        resp["citations"][0]["page"] = 99
        resp["citations"][0]["paper_id"] = "9999.99999"
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertGreaterEqual(ver["n_metadata_errors"], 2)
        self.assertFalse(ver["all_claims_supported"])

    def test_multiple_claims_with_different_supporting_passages(self):
        llm = _StubLLM(
            "Scale disequilibrium is caused by bilinear upsampling [E1]. "
            "With ConvNeXt-B on ADE20K, ScaleEqualizer improves mIoU by +0.308 points [E2]."
        )
        resp, ev_map, _ = build_qa_response_from_llm("Explain cause and ConvNeXt-B gain.", _sample_passages(), llm)
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertTrue(ver["all_claims_supported"])
        self.assertEqual(ver["n_claims"], 2)
        self.assertEqual(ver["claims"][0]["cited_evidence_ids"], ["E1"])
        self.assertEqual(ver["claims"][1]["cited_evidence_ids"], ["E2"])

    def test_output_schema_validation_rejects_extra_fields(self):
        ver = verify_qa_response({"answer": "hi", "unexpected_field": 123}, {}, {})
        self.assertFalse(ver["schema_valid"])
        self.assertFalse(ver["all_claims_supported"])

    def test_raw_model_output_and_outcomes_preserved(self):
        # 1. Missing citations gate rejection preserves raw output
        llm_nocit = _StubLLM("Scale disequilibrium is caused by bilinear upsampling.")
        trace1 = build_qa_trace_from_llm("Why?", _sample_passages(), llm_nocit)
        self.assertEqual(trace1["raw_model_output"], "Scale disequilibrium is caused by bilinear upsampling.")
        self.assertEqual(trace1["generation_outcome"], "rejected_missing_citations")
        self.assertTrue(trace1["post_gate_qa_response"]["insufficient_evidence"])
        self.assertEqual(trace1["post_gate_qa_response"]["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)

        # 2. Invalid evidence ID rejection preserves raw output
        llm_bad_eid = _StubLLM("Scale disequilibrium occurs [E99].")
        trace2 = build_qa_trace_from_llm("Why?", _sample_passages(), llm_bad_eid)
        self.assertEqual(trace2["raw_model_output"], "Scale disequilibrium occurs [E99].")
        self.assertEqual(trace2["generation_outcome"], "rejected_invalid_evidence_ids")

        # 3. Explicit abstention
        llm_abs = _StubLLM(INSUFFICIENT_EVIDENCE_RESPONSE)
        trace3 = build_qa_trace_from_llm("Why?", _sample_passages(), llm_abs)
        self.assertEqual(trace3["raw_model_output"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertEqual(trace3["generation_outcome"], "model_explicitly_abstained")

        # 4. Execution error
        llm_err = _StubLLM(LLMServiceError("timeout"))
        trace4 = build_qa_trace_from_llm("Why?", _sample_passages(), llm_err)
        self.assertIsNone(trace4["raw_model_output"])
        self.assertEqual(trace4["generation_outcome"], "execution_error")
        self.assertIn("timeout", trace4["execution_error"])

    def test_uncited_genuine_quote_not_classified_as_fabricated(self):
        passages = _sample_passages()
        # Claim 1 cites [E1], Claim 2 has no [E#] but quotes genuine text from E2 / canonical paper
        resp = {
            "answer": (
                'Scale disequilibrium is caused by bilinear upsampling [E1]. '
                'The paper also notes "ScaleEqualizer improves mIoU by +0.308 points" in ADE20K.'
            ),
            "citations": [
                {
                    "evidence_id": "E1",
                    "paper_id": "2402.01149",
                    "section": "introduction",
                    "page": 1,
                    "chunk_id": "2402.01149_v2_chunk_0",
                }
            ],
            "insufficient_evidence": False,
            "citation_errors": [],
        }
        ev_map = {
            "E1": passages[0],
            "E2": passages[1],
        }
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertEqual(ver["n_fabricated_quotes"], 0)
        self.assertEqual(ver["n_quotes_in_canonical"], 1)
        self.assertEqual(ver["n_quotes_in_retrieved"], 1)
        self.assertEqual(ver["n_quotes_in_cited"], 0)
        self.assertEqual(ver["n_missing_citation_claims"], 1)
        self.assertEqual(ver["claims"][1]["quote_checks"][0]["status"], "uncited_genuine_quote")
        self.assertIn("missing_citation", ver["claims"][1]["structural_failure_reasons"])

    def test_quote_in_other_retrieved_passage_distinguished_from_fabricated(self):
        passages = _sample_passages()
        # Quotes E2's text while citing [E1]
        llm = _StubLLM('The authors report "ScaleEqualizer improves mIoU by +0.308 points" [E1].')
        resp, ev_map, _ = build_qa_response_from_llm("What gain?", passages, llm)
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertEqual(ver["n_fabricated_quotes"], 0)
        self.assertEqual(ver["claims"][0]["quote_checks"][0]["status"], "quote_not_in_cited_passage")
        self.assertTrue(ver["claims"][0]["quote_checks"][0]["in_canonical"])
        self.assertTrue(ver["claims"][0]["quote_checks"][0]["in_retrieved"])
        self.assertFalse(ver["claims"][0]["quote_checks"][0]["in_cited"])

    def test_document_reference_numbers_excluded_from_unsupported_numbers(self):
        passages = _sample_passages()
        llm = _StubLLM(
            "In Table 6, Figure 4, Equation 1, and Section 4.1, "
            "ScaleEqualizer improves mIoU by +0.308 points [E2]."
        )
        resp, ev_map, _ = build_qa_response_from_llm("What gain?", passages, llm)
        ver = verify_qa_response(resp, ev_map, _sample_canonical())
        self.assertEqual(ver["n_unsupported_numbers"], 0)
        self.assertTrue(ver["claims"][0]["structurally_supported"])

    def test_lexical_overlap_separated_as_heuristic_not_semantic_entailment(self):
        passages = _sample_passages()
        llm = _StubLLM("This method yields a noticeable accuracy boost [E2].")
        resp, ev_map, _ = build_qa_response_from_llm("What gain?", passages, llm)
        ver = verify_qa_response(resp, ev_map, _sample_canonical(), min_lexical_overlap=0.5)
        self.assertTrue(ver["claims"][0]["structurally_supported"])
        self.assertEqual(ver["claims"][0]["structural_failure_reasons"], [])
        self.assertTrue(any(f.startswith("heuristic_low_evidence_overlap:") for f in ver["claims"][0]["heuristic_flags"]))
        self.assertIn("heuristic proxy", ver["heuristic_note"].lower())

    def test_v2_prompt_has_one_shot_and_ablation_comparison(self):
        self.assertIn("[E1]", QA_SYSTEM_PROMPT_v2)
        self.assertIn("[E3]", QA_SYSTEM_PROMPT_v2)
        self.assertIn(INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT_v2)

        def _row(qid, ans, outcome, insf):
            return {
                "id": qid,
                "paper_id": "2111.08647",
                "type": "comparison",
                "answerable": ans,
                "question": "q?",
                "retrieval_sufficiency": {"status": "complete" if ans else "not_applicable_unanswerable"},
                "generation_outcome": outcome,
                "post_gate_qa_response": {"insufficient_evidence": insf},
                "citation_verification": {
                    "verification_status": "not_applicable" if insf else "all_claims_supported",
                    "n_supported_claims": 0 if insf else 1,
                    "n_claims": 0 if insf else 1,
                },
                "automatic_token_f1_proxy": 0.0 if insf else 0.5,
                "raw_model_output": "raw",
            }

        # Include all 5 spotlight IDs in minimal mock arms
        qids = ["2111.08647_q04", "2111.08647_q10", "2111.08647_q11", "2111.08647_q12", "2111.08647_q13"]
        arm_a = {
            "summary": {"model": "m", "generation_options": {}},
            "per_question": [
                _row("2111.08647_q04", True, "rejected_missing_citations", True),
                _row("2111.08647_q10", True, "answered_with_citations", False),
                _row("2111.08647_q11", True, "rejected_missing_citations", True),
                _row("2111.08647_q12", True, "answered_with_citations", False),
                _row("2111.08647_q13", False, "answered_with_citations", False),
            ],
        }
        arm_b = {
            "summary": {"model": "m", "generation_options": {}},
            "per_question": [
                _row("2111.08647_q04", True, "answered_with_citations", False),
                _row("2111.08647_q10", True, "rejected_missing_citations", True),
                _row("2111.08647_q11", True, "rejected_missing_citations", True),
                _row("2111.08647_q12", True, "answered_with_citations", False),
                _row("2111.08647_q13", False, "model_explicitly_abstained", True),
            ],
        }
        comp = build_ablation_comparison(arm_a, arm_b)
        tr = comp["outcome_transitions"]
        self.assertEqual(tr["citation_compliance_improved"], ["2111.08647_q04"])
        self.assertEqual(tr["citation_compliance_regressed"], ["2111.08647_q10"])
        self.assertEqual(tr["both_arms_failed_citation_validation"], ["2111.08647_q11"])
        self.assertEqual(tr["both_arms_valid_cited_answers"], ["2111.08647_q12"])
        self.assertEqual(tr["model_abstention_improved"], ["2111.08647_q13"])
        self.assertEqual(comp["v2_rejected_by_citation_gate"], ["2111.08647_q10", "2111.08647_q11"])
        self.assertEqual(comp["v2_unanswerable_false_answers"], [])

        # Gate-rejected unanswerable must not be classified as model_abstention_improved
        r_a_unans = _row("q_u", False, "rejected_missing_citations", True)
        r_b_unans = _row("q_u", False, "rejected_missing_citations", True)
        self.assertEqual(
            classify_outcome_transition(r_a_unans, r_b_unans),
            "both_arms_failed_citation_validation",
        )
        r_err = _row("q_e", False, "execution_error", True)
        self.assertEqual(
            classify_outcome_transition(r_err, r_err),
            "both_arms_execution_errors",
        )

    def test_quote_classification_distinguishes_all_six_statuses_and_nfkc(self):
        passages = _sample_passages()
        # Canonical has ligature 'Deﬁnition' and an extra phrase not in retrieved chunks
        canonical = {
            "2402.01149": (
                "Deﬁnition of Scale disequilibrium is caused by bilinear upsampling across parallel branches. "
                "Only canonical text contains this extra sentence."
            )
        }
        # Retrieved E1 has ASCII 'Definition' + a phrase missing from canonical
        passages_mod = [
            {
                **passages[0],
                "evidence_text": "Definition of Scale disequilibrium is caused by bilinear upsampling. Retrieved-only phrasing appears here.",
            },
            passages[1],
        ]
        ev_map = {"E1": passages_mod[0], "E2": passages_mod[1]}

        # 1. verified_in_canonical_and_retrieved (with NFKC ligature match)
        r1, _, _ = build_qa_response_from_llm(
            "q?", passages_mod, _StubLLM('The paper states "Deﬁnition of Scale disequilibrium is caused by bilinear upsampling" [E1].')
        )
        v1 = verify_qa_response(r1, ev_map, canonical)
        self.assertEqual(v1["claims"][0]["quote_checks"][0]["status"], "verified_in_canonical_and_retrieved")
        self.assertEqual(v1["n_fabricated_quotes"], 0)

        # 2. retrieved_only_canonical_mismatch (exists in retrieved, missing in canonical -> NOT fabricated!)
        r2, _, _ = build_qa_response_from_llm(
            "q?", passages_mod, _StubLLM('The chunk says "Retrieved-only phrasing appears here" [E1].')
        )
        v2 = verify_qa_response(r2, ev_map, canonical)
        self.assertEqual(v2["claims"][0]["quote_checks"][0]["status"], "retrieved_only_canonical_mismatch")
        self.assertEqual(v2["n_fabricated_quotes"], 0)
        self.assertTrue(v2["claims"][0]["quote_checks"][0]["in_retrieved"])
        self.assertFalse(v2["claims"][0]["quote_checks"][0]["in_canonical"])

        # 3. canonical_only (exists in canonical, not in retrieved/cited)
        r3, _, _ = build_qa_response_from_llm(
            "q?", passages_mod, _StubLLM('The paper writes "Only canonical text contains this extra sentence" [E1].')
        )
        v3 = verify_qa_response(r3, ev_map, canonical)
        self.assertEqual(v3["claims"][0]["quote_checks"][0]["status"], "canonical_only")
        self.assertEqual(v3["n_fabricated_quotes"], 0)

    def test_abstention_semantics_separate_gate_rejections_and_exec_errors(self):
        from pathlib import Path as _P

        class _L:
            model = "m"
            options = {}

        def _full_row(qid, ans, outcome, exec_err=None):
            insf = outcome != "answered_with_citations"
            return {
                "id": qid,
                "paper_id": "p",
                "type": "comparison" if ans else "unanswerable",
                "answerable": ans,
                "question": "q?",
                "expected_answer": "e",
                "retrieved_chunk_ids": ["c1"],
                "retrieval_sufficiency": {"status": "complete" if ans else "not_applicable_unanswerable"},
                "raw_model_output": None if exec_err else "raw",
                "post_gate_qa_response": {"insufficient_evidence": insf, "citations": []},
                "generation_outcome": outcome,
                "execution_error": exec_err,
                "citation_verification": {
                    "verification_status": "not_applicable",
                    "n_claims": 0,
                    "n_supported_claims": 0,
                    "n_structurally_supported_claims": 0,
                    "n_metadata_errors": 0,
                    "n_unsupported_numbers": 0,
                    "n_fabricated_quotes": 0,
                    "n_heuristic_flagged_claims": 0,
                    "all_claims_supported": None,
                },
                "raw_output_verification": {
                    "n_claims": 0,
                    "n_missing_citation_claims": 0,
                    "n_invalid_eid_claims": 0,
                    "n_unsupported_numbers": 0,
                    "n_fabricated_quotes": 0,
                    "n_quotes_total": 0,
                    "n_quotes_in_canonical": 0,
                    "n_quotes_in_retrieved": 0,
                    "n_quotes_in_cited": 0,
                },
                "automatic_token_f1_proxy": 0.0,
                "raw_automatic_token_f1_proxy": 0.0,
            }

        rows = [
            _full_row("a1", True, "answered_with_citations"),
            _full_row("u1", False, "model_explicitly_abstained"),
            _full_row("u2", False, "rejected_missing_citations"),
            _full_row("u3", False, "execution_error", exec_err="timeout"),
        ]
        summary = _summarize_arm("arm_a", "v1", "sys", _L(), _P("v2.json"), 8, rows)
        ab = summary["answer_behavior"]
        self.assertEqual(ab["genuine_model_abstentions_total"], 1)
        self.assertEqual(ab["unanswerable_genuine_model_abstentions"], 1)
        self.assertEqual(ab["unanswerable_gate_rejected_unverified"], 1)
        self.assertEqual(ab["execution_errors_total"], 1)
        self.assertEqual(ab["answers_passed_citation_gate_total"], 1)

    def test_human_review_queue_selection_and_columns(self):
        chunks = {
            f"c{i}": {
                "chunk_id": f"c{i}",
                "paper_id": "2111.08647",
                "section": "intro",
                "subsection": None,
                "page": i,
                "evidence_text": f"Evidence {i}.",
            }
            for i in range(1, 9)
        }
        all_8 = [f"c{i}" for i in range(1, 9)]

        def _r(qid, ans, outcome, raw_text="raw [E1][E2]"):
            return {
                "id": qid,
                "paper_id": "2111.08647",
                "type": "comparison" if ans else "unanswerable",
                "answerable": ans,
                "question": "Q?",
                "expected_answer": "E",
                "retrieved_chunk_ids": all_8,
                "retrieval_sufficiency": {"status": "complete" if ans else "not_applicable_unanswerable"},
                "raw_model_output": raw_text,
                "post_gate_qa_response": {
                    "citations": [{"evidence_id": "E1"}] if outcome == "answered_with_citations" else [],
                    "insufficient_evidence": outcome != "answered_with_citations",
                },
                "generation_outcome": outcome,
                "raw_output_verification": {"claims": []},
            }

        arm = {
            "per_question": [
                _r("q_ans_ok", True, "answered_with_citations", raw_text="Answer [E1]."),
                _r("q_ans_rej", True, "rejected_missing_citations", raw_text="No cite."),
                _r("q_unans", False, "rejected_invalid_evidence_ids", raw_text="Bad cite [E9]."),
            ]
        }
        q = build_human_review_queue(arm, arm, chunks)
        self.assertEqual([item["question_id"] for item in q], ["q_ans_ok", "q_unans", "q_ans_ok", "q_unans"])
        for col in (
            "retrieved_evidence_text",
            "raw_referenced_evidence_ids",
            "post_gate_cited_evidence_ids",
            "post_gate_cited_evidence_text",
            "semantic_output_kind",
            "citation_format_violation",
            "semantically_correct",
            "supported_by_cited_evidence",
            "correct_citation",
            "unsupported_or_fabricated_content",
            "correct_abstention_decision",
            "reviewer_notes",
        ):
            self.assertIn(col, q[0])

        # Every review row contains all retrieved top-8 passages
        for row in q:
            for idx in range(1, 9):
                self.assertIn(f"[E{idx}]", row["retrieved_evidence_text"])
                self.assertIn(f"Evidence {idx}.", row["retrieved_evidence_text"])

        # Raw references and post-gate citations remain distinct on gate-rejected unanswerable row
        unans_row = q[1]
        self.assertEqual(unans_row["raw_referenced_evidence_ids"], "E9")
        self.assertEqual(unans_row["post_gate_cited_evidence_ids"], "")
        self.assertEqual(unans_row["post_gate_cited_evidence_text"], "")

    def test_abstention_classifier_v2_and_q13_q14_transitions(self):
        # 1. Exact abstention -> clean_explicit_abstention
        k1, v1 = classify_semantic_output_kind(INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertEqual((k1, v1), ("clean_explicit_abstention", False))

        # 2. Exact abstention + [E1] -> abstention_with_trailing_citations
        k2, v2 = classify_semantic_output_kind(f"{INSUFFICIENT_EVIDENCE_RESPONSE} [E1]")
        self.assertEqual((k2, v2), ("abstention_with_trailing_citations", True))

        # 3. Exact abstention + [E1]..[E8] -> abstention_with_trailing_citations (not substantive)
        k3, v3 = classify_semantic_output_kind(
            f"{INSUFFICIENT_EVIDENCE_RESPONSE} [E1][E2][E3][E4][E5][E6][E7][E8]"
        )
        self.assertEqual((k3, v3), ("abstention_with_trailing_citations", True))

        # 4. Abstention followed by substantive prose -> substantive_answer (not clean abstention)
        k4, v4 = classify_semantic_output_kind(
            f"{INSUFFICIENT_EVIDENCE_RESPONSE} However, Table 6 shows 78.22 [E1]."
        )
        self.assertEqual((k4, v4), ("substantive_answer", False))

        # 5. Genuine substantive answer -> substantive_answer
        k5, v5 = classify_semantic_output_kind("Label Aug achieves 78.22 [E1].")
        self.assertEqual((k5, v5), ("substantive_answer", False))

        # 6. Execution error -> execution_error
        k6, v6 = classify_semantic_output_kind(None, execution_error="Ollama timeout")
        self.assertEqual((k6, v6), ("execution_error", False))

        # 7. q13 & q14 transitions
        q13_a = {
            "answerable": False,
            "generation_outcome": "answered_with_citations",
            "semantic_output_kind": "substantive_answer",
        }
        q13_b = {
            "answerable": False,
            "generation_outcome": "answered_with_citations",
            "semantic_output_kind": "abstention_with_trailing_citations",
        }
        self.assertEqual(
            classify_audited_transition(q13_a, q13_b),
            "abstention_improved_with_citation_format_violation",
        )

        q14_a = {
            "answerable": False,
            "generation_outcome": "model_explicitly_abstained",
            "semantic_output_kind": "clean_explicit_abstention",
        }
        q14_b = {
            "answerable": False,
            "generation_outcome": "answered_with_citations",
            "semantic_output_kind": "abstention_with_trailing_citations",
        }
        self.assertEqual(
            classify_audited_transition(q14_a, q14_b),
            "both_arms_abstained_with_citation_format_violation",
        )

        # 8. Trailing-citation abstention does not count as verified claim or candidate false answer
        chunks = {
            "c1": {
                "chunk_id": "c1",
                "paper_id": "2111.08647",
                "section": "intro",
                "subsection": None,
                "page": 1,
                "evidence_text": "Evidence one.",
            }
        }
        raw_arm = {
            "summary": {
                "model": "qwen2.5:3b",
                "generation_options": {},
                "retrieval_source": "v2.json",
                "retrieval_top_k": 8,
            },
            "per_question": [
                {
                    "id": "2111.08647_q13",
                    "paper_id": "2111.08647",
                    "type": "unanswerable",
                    "answerable": False,
                    "question": "q?",
                    "expected_answer": "Unanswerable",
                    "retrieved_chunk_ids": ["c1"],
                    "retrieval_sufficiency": {"status": "not_applicable_unanswerable"},
                    "raw_model_output": f"{INSUFFICIENT_EVIDENCE_RESPONSE} [E1]",
                    "post_gate_qa_response": {
                        "answer": f"{INSUFFICIENT_EVIDENCE_RESPONSE} [E1]",
                        "citations": [{
                            "evidence_id": "E1",
                            "paper_id": "2111.08647",
                            "section": "intro",
                            "page": 1,
                            "chunk_id": "c1",
                        }],
                        "insufficient_evidence": False,
                        "citation_errors": [],
                    },
                    "generation_outcome": "answered_with_citations",
                    "execution_error": None,
                }
            ],
        }
        recomputed = recompute_arm_with_audit_v2(
            raw_arm, "arm_b", "v2", chunks, {"2111.08647": "Evidence one."}
        )
        u = recomputed["summary"]["unanswerable"]
        self.assertEqual(u["abstentions_with_trailing_citations"], 1)
        self.assertEqual(u["candidate_false_answer_pending_human_review"], 0)
        self.assertEqual(recomputed["summary"]["citation_and_grounding"]["post_gate_claims_total"], 0)

    def test_answerable_transitions_and_expanded_review_queue_v3(self):
        # 1. Substantive gate-passing answer -> clean explicit abstention = answerable_abstention_regressed
        a_ok = {
            "answerable": True,
            "generation_outcome": "answered_with_citations",
            "semantic_output_kind": "substantive_answer",
        }
        b_clean_abs = {
            "answerable": True,
            "generation_outcome": "model_explicitly_abstained",
            "semantic_output_kind": "clean_explicit_abstention",
        }
        self.assertEqual(
            classify_audited_transition(a_ok, b_clean_abs),
            "answerable_abstention_regressed",
        )

        # 2. Substantive gate-passing answer -> abstention with trailing citations != citation regression
        b_trail_abs = {
            "answerable": True,
            "generation_outcome": "answered_with_citations",
            "semantic_output_kind": "abstention_with_trailing_citations",
        }
        tr2 = classify_audited_transition(a_ok, b_trail_abs)
        self.assertEqual(tr2, "answerable_abstention_with_citation_violation")
        self.assertNotEqual(tr2, "citation_compliance_regressed")

        # 3. Substantive answer rejected by gate -> citation_compliance_regressed
        b_gate_rej = {
            "answerable": True,
            "generation_outcome": "rejected_missing_citations",
            "semantic_output_kind": "substantive_answer",
        }
        self.assertEqual(
            classify_audited_transition(a_ok, b_gate_rej),
            "citation_compliance_regressed",
        )

        # 4. Expanded human-review queue includes answerable explicit abstentions from either arm (2 records per Q)
        chunks = {
            "c1": {
                "chunk_id": "c1",
                "paper_id": "2111.08647",
                "section": "intro",
                "subsection": None,
                "page": 1,
                "evidence_text": "Evidence one.",
            }
        }

        def _row(qid, ans, outcome, sem_kind, raw_txt):
            return {
                "id": qid,
                "paper_id": "2111.08647",
                "type": "comparison" if ans else "unanswerable",
                "answerable": ans,
                "question": "Q?",
                "expected_answer": "E",
                "retrieved_chunk_ids": ["c1"],
                "retrieval_sufficiency": {"status": "complete" if ans else "not_applicable_unanswerable"},
                "raw_model_output": raw_txt,
                "post_gate_qa_response": {
                    "citations": [{"evidence_id": "E1"}] if outcome == "answered_with_citations" else [],
                    "insufficient_evidence": outcome != "answered_with_citations",
                },
                "generation_outcome": outcome,
                "semantic_output_kind": sem_kind,
                "citation_format_violation": sem_kind == "abstention_with_trailing_citations",
                "raw_output_verification": {"claims": []},
            }

        arm_a = {
            "per_question": [
                _row("q_ans_abs", True, "rejected_missing_citations", "substantive_answer", "No cite."),
                _row("q_ans_skip", True, "rejected_missing_citations", "substantive_answer", "No cite."),
            ]
        }
        arm_b = {
            "per_question": [
                _row("q_ans_abs", True, "model_explicitly_abstained", "clean_explicit_abstention", INSUFFICIENT_EVIDENCE_RESPONSE),
                _row("q_ans_skip", True, "rejected_missing_citations", "substantive_answer", "Still no cite."),
            ]
        }
        q = build_human_review_queue(arm_a, arm_b, chunks)
        self.assertEqual(
            [(item["arm"], item["question_id"]) for item in q],
            [("arm_a", "q_ans_abs"), ("arm_b", "q_ans_abs")],
        )


if __name__ == "__main__":
    unittest.main()
