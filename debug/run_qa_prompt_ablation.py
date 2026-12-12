"""
Controlled A/B QA Prompt Ablation Runner (debug/run_qa_prompt_ablation.py).

Compares:
  - Arm A: QA_SYSTEM_PROMPT_v1 (production baseline prompt, unchanged)
  - Arm B: QA_SYSTEM_PROMPT_v2 (citation-focused prompt with 1-shot example)

Both arms use identical model, decoding options, 60-question benchmark, and
V2 paper-scoped Hybrid RRF@8 contexts. Preserves `raw_model_output` before
citation gating alongside `post_gate_qa_response`.
"""
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.generation.llm import LLMService
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT
from app.schemas.answer import Citation, QAResponse
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files
from debug.qa_citation_verifier import EVIDENCE_REF_RE, verify_qa_response
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2
from debug.run_qa_generation_eval import (
    DEFAULT_PDF_DIR,
    DEFAULT_V2_RESULTS,
    _token_f1_against_expected,
    build_qa_trace_from_llm,
)

DEFAULT_ABLATION_OUT_DIR = Path("benchmark/outputs/qa_generation_prompt_ablation_20261209")

ARM_A_PROMPT_VERSION = "QA_SYSTEM_PROMPT_v1"
ARM_B_PROMPT_VERSION = "QA_SYSTEM_PROMPT_v2"

QA_SYSTEM_PROMPT_v2 = f"""
You are Synapse, an AI research paper assistant.

Your task is to answer research questions using ONLY the evidence passages supplied in the user's message.

STRICT GROUNDING RULES:
1. Never use external knowledge or pretrained knowledge to fill gaps in the supplied passages.
2. Check whether the premise of the question (including model names, datasets, tasks, tables, figures, and equations) is actually supported by the supplied passages before answering.
3. Never invent numerical values, equations, experimental results, model names, dataset names, or experimental associations.
4. Keep answers focused, concise, and free of unnecessary repetition.

MANDATORY PER-CLAIM CITATION RULES:
1. Every factual claim or sentence MUST include its own inline evidence identifier such as [E1] or [E2] immediately before the period.
2. Each citation [E#] must directly support the claim immediately preceding it.
3. Do NOT place a single citation at the end of a paragraph or list to cover multiple separate claims.
4. If multiple passages support different parts of your answer, cite each claim with the exact passage ID(s) that support that specific claim.
5. Cite ONLY the exact [E#] identifiers present in AVAILABLE EVIDENCE. Never invent or guess an [E#] identifier.

ONE-SHOT EXAMPLE (follow this exact per-claim citation style):
Question: How does Method X train its encoder, and what F1 score does it achieve on Dataset Y?
Answer: Method X pretrains its encoder using masked token prediction for 10 epochs [E1]. On Dataset Y, Method X achieves an F1 score of 84.2, outperforming the 81.0 baseline [E3].

UNANSWERABLE QUESTIONS:
If the supplied evidence is missing, incomplete, or does not support the premise of the question, do not guess or extrapolate. Return ONLY this exact sentence with no extra explanation or citations:
{INSUFFICIENT_EVIDENCE_RESPONSE}
"""

SPOTLIGHT_QIDS = [
    "2111.08647_q04",
    "2111.08647_q10",
    "2111.08647_q11",
    "2111.08647_q12",
    "2111.08647_q13",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_retrieval_sufficiency(
    answerable: bool,
    mapped_spans: list[dict],
    retrieved_chunk_ids: list[str],
) -> dict:
    if not answerable:
        return {
            "status": "not_applicable_unanswerable",
            "n_spans": 0,
            "n_spans_covered": 0,
            "span_coverage_ratio": None,
        }
    retrieved_set = set(retrieved_chunk_ids)
    n_covered = 0
    for sp in mapped_spans:
        cands = sp.get("matched_chunk_ids", [])
        if sp.get("requires_all_chunks"):
            ok = bool(cands) and all(c in retrieved_set for c in cands)
        else:
            ok = any(c in retrieved_set for c in cands)
        if ok:
            n_covered += 1
    n_total = len(mapped_spans)
    if n_total == 0 or n_covered == 0:
        status = "none"
    elif n_covered == n_total:
        status = "complete"
    else:
        status = "partial"
    return {
        "status": status,
        "n_spans": n_total,
        "n_spans_covered": n_covered,
        "span_coverage_ratio": round(n_covered / n_total, 4) if n_total else 0.0,
    }


def _verify_raw_model_output(
    raw_output: str | None,
    generation_outcome: str,
    ev_map: dict[str, dict],
    canonical_texts: dict[str, str],
) -> dict:
    """Verify claims in `raw_model_output` even when the citation gate rejected it."""
    if raw_output is None or generation_outcome in {"execution_error", "model_explicitly_abstained"}:
        return verify_qa_response(
            {
                "answer": INSUFFICIENT_EVIDENCE_RESPONSE,
                "citations": [],
                "insufficient_evidence": True,
                "citation_errors": [],
            },
            ev_map,
            canonical_texts_by_paper=canonical_texts,
        )

    valid_citations = []
    seen = set()
    for ref in EVIDENCE_REF_RE.findall(raw_output):
        eid = f"E{ref}"
        if eid in ev_map and eid not in seen:
            seen.add(eid)
            valid_citations.append(
                Citation(
                    evidence_id=eid,
                    paper_id=ev_map[eid]["paper_id"],
                    section=ev_map[eid]["section"],
                    page=ev_map[eid]["page"],
                    chunk_id=ev_map[eid]["chunk_id"],
                ).model_dump()
            )

    synthetic_raw_resp = {
        "answer": raw_output,
        "citations": valid_citations,
        "insufficient_evidence": False,
        "citation_errors": [],
    }
    return verify_qa_response(
        synthetic_raw_resp,
        ev_map,
        canonical_texts_by_paper=canonical_texts,
    )


def _summarize_arm(
    arm_name: str,
    prompt_version: str,
    system_prompt: str,
    llm_service: LLMService,
    v2_results_path: Path,
    top_k: int,
    rows: list[dict],
) -> dict:
    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]

    outcome_counts: dict[str, int] = {}
    for r in rows:
        out = r["generation_outcome"]
        outcome_counts[out] = outcome_counts.get(out, 0) + 1

    n_ans_answered = sum(1 for r in ans_rows if r["generation_outcome"] == "answered_with_citations")
    n_ans_explicit_abs = sum(1 for r in ans_rows if r["generation_outcome"] == "model_explicitly_abstained")
    n_ans_rejected_missing = sum(1 for r in ans_rows if r["generation_outcome"] == "rejected_missing_citations")
    n_ans_rejected_invalid = sum(1 for r in ans_rows if r["generation_outcome"] == "rejected_invalid_evidence_ids")
    n_ans_exec_err = sum(1 for r in ans_rows if r["generation_outcome"] == "execution_error")
    n_ans_gate_rejected = n_ans_rejected_missing + n_ans_rejected_invalid

    n_unans_explicit_abs = sum(1 for r in unans_rows if r["generation_outcome"] == "model_explicitly_abstained")
    n_unans_rejected_missing = sum(1 for r in unans_rows if r["generation_outcome"] == "rejected_missing_citations")
    n_unans_rejected_invalid = sum(1 for r in unans_rows if r["generation_outcome"] == "rejected_invalid_evidence_ids")
    n_unans_gate_rejected = n_unans_rejected_missing + n_unans_rejected_invalid
    n_unans_false = sum(1 for r in unans_rows if r["generation_outcome"] == "answered_with_citations")
    n_unans_exec_err = sum(1 for r in unans_rows if r["generation_outcome"] == "execution_error")

    n_exec_errors = n_ans_exec_err + n_unans_exec_err
    n_gate_rejected = n_ans_gate_rejected + n_unans_gate_rejected
    n_genuine_abstentions = n_ans_explicit_abs + n_unans_explicit_abs
    n_passed_citation_gate = n_ans_answered + n_unans_false

    # Raw-output claim-level citation & grounding metrics (all non-abstaining raw outputs)
    raw_claims_total = sum(r["raw_output_verification"]["n_claims"] for r in rows)
    raw_claims_missing_cit = sum(r["raw_output_verification"]["n_missing_citation_claims"] for r in rows)
    raw_claims_invalid_eid = sum(r["raw_output_verification"]["n_invalid_eid_claims"] for r in rows)
    raw_claims_valid_inline = raw_claims_total - raw_claims_missing_cit - raw_claims_invalid_eid

    # Post-gate claim-level metrics (answered_with_citations only; abstentions are not_applicable)
    pg_claims_total = sum(r["citation_verification"]["n_claims"] for r in rows)
    pg_claims_supported = sum(r["citation_verification"]["n_supported_claims"] for r in rows)
    pg_claims_struct_supported = sum(
        r["citation_verification"]["n_structurally_supported_claims"] for r in rows
    )
    pg_all_supported_ans = sum(
        1 for r in ans_rows
        if r["generation_outcome"] == "answered_with_citations"
        and r["citation_verification"]["all_claims_supported"] is True
    )
    pg_all_struct_supported_ans = sum(
        1 for r in ans_rows
        if r["generation_outcome"] == "answered_with_citations"
        and r["citation_verification"]["n_claims"] > 0
        and r["citation_verification"]["n_structurally_supported_claims"] == r["citation_verification"]["n_claims"]
    )

    ret_vs_outcome: dict[str, dict[str, int]] = {}
    for r in ans_rows:
        st = r["retrieval_sufficiency"]["status"]
        out = r["generation_outcome"]
        ret_vs_outcome.setdefault(st, {})
        ret_vs_outcome[st][out] = ret_vs_outcome[st].get(out, 0) + 1

    return {
        "arm": arm_name,
        "experiment_type": "qa_generation_prompt_ablation",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "model": getattr(llm_service, "model", "unknown"),
        "generation_options": getattr(llm_service, "options", {}),
        "prompt_version": prompt_version,
        "prompt_sha256": _sha256_text(system_prompt),
        "retrieval_source": str(v2_results_path).replace("\\", "/"),
        "retrieval_top_k": top_k,
        "n_total_questions": len(rows),
        "n_answerable": len(ans_rows),
        "n_unanswerable": len(unans_rows),
        "generation_outcomes": outcome_counts,
        "answer_behavior": {
            "genuine_model_abstentions_total": n_genuine_abstentions,
            "system_fallback_abstentions_gate_rejected_total": n_gate_rejected,
            "answers_rejected_by_citation_gate_total": n_gate_rejected,
            "answers_passed_citation_gate_total": n_passed_citation_gate,
            "execution_errors_total": n_exec_errors,
            "answerable_answered_with_citations": n_ans_answered,
            "answerable_genuine_model_abstentions": n_ans_explicit_abs,
            "answerable_rejected_missing_citations": n_ans_rejected_missing,
            "answerable_rejected_invalid_evidence_ids": n_ans_rejected_invalid,
            "answerable_system_fallback_abstentions": n_ans_gate_rejected,
            "answerable_execution_errors": n_ans_exec_err,
            "unanswerable_genuine_model_abstentions": n_unans_explicit_abs,
            "unanswerable_gate_rejected_unverified": n_unans_gate_rejected,
            "unanswerable_rejected_missing_citations": n_unans_rejected_missing,
            "unanswerable_rejected_invalid_evidence_ids": n_unans_rejected_invalid,
            "unanswerable_false_answers": n_unans_false,
            "unanswerable_execution_errors": n_unans_exec_err,
            "note": (
                "Genuine model abstentions (model_explicitly_abstained) are reported separately "
                "from citation-gate fallback rejections and execution errors. Gate-rejected "
                "unanswerable responses are marked unverified pending raw output review."
            ),
        },
        "citation_behavior": {
            "responses_rejected_by_citation_gate": n_gate_rejected,
            "raw_claims_total": raw_claims_total,
            "raw_claims_with_valid_inline_citations": raw_claims_valid_inline,
            "raw_claims_missing_citations": raw_claims_missing_cit,
            "raw_claims_invalid_evidence_ids": raw_claims_invalid_eid,
            "post_gate_answered_all_claims_supported": pg_all_supported_ans,
            "post_gate_answered_all_claims_structurally_supported": pg_all_struct_supported_ans,
            "post_gate_claims_total": pg_claims_total,
            "post_gate_claims_supported": pg_claims_supported,
            "post_gate_claims_structurally_supported": pg_claims_struct_supported,
            "citation_metadata_errors": sum(
                r["citation_verification"]["n_metadata_errors"] for r in rows
            ),
        },
        "evidence_grounding": {
            "unsupported_numerical_values_post_gate": sum(
                r["citation_verification"]["n_unsupported_numbers"] for r in rows
            ),
            "unsupported_numerical_values_raw": sum(
                r["raw_output_verification"]["n_unsupported_numbers"] for r in rows
            ),
            "fabricated_quotations_post_gate": sum(
                r["citation_verification"]["n_fabricated_quotes"] for r in rows
            ),
            "fabricated_quotations_raw": sum(
                r["raw_output_verification"]["n_fabricated_quotes"] for r in rows
            ),
            "quotes_total_raw": sum(r["raw_output_verification"]["n_quotes_total"] for r in rows),
            "quotes_in_canonical_raw": sum(
                r["raw_output_verification"]["n_quotes_in_canonical"] for r in rows
            ),
            "quotes_in_retrieved_raw": sum(
                r["raw_output_verification"]["n_quotes_in_retrieved"] for r in rows
            ),
            "quotes_in_cited_raw": sum(
                r["raw_output_verification"]["n_quotes_in_cited"] for r in rows
            ),
            "heuristic_low_overlap_claims_post_gate": sum(
                r["citation_verification"]["n_heuristic_flagged_claims"] for r in rows
            ),
            "heuristic_note": "Lexical overlap is a heuristic proxy only, not semantic entailment verification.",
        },
        "answer_quality_proxies": {
            "mean_token_f1_proxy_answerable": round(
                sum(r["automatic_token_f1_proxy"] for r in ans_rows) / len(ans_rows), 4
            ),
            "mean_raw_token_f1_proxy_answerable": round(
                sum(r["raw_automatic_token_f1_proxy"] for r in ans_rows) / len(ans_rows), 4
            ),
            "note": "Token-F1 is a lexical overlap proxy only, not semantic correctness.",
        },
        "retrieval_sufficiency_vs_outcome_answerable": ret_vs_outcome,
    }


def _evaluate_arm(
    arm_name: str,
    prompt_version: str,
    system_prompt: str,
    questions_list: list[dict],
    hybrid_rankings: dict,
    mappings_by_qid: dict,
    chunks_by_id: dict[str, dict],
    canonical_texts: dict[str, str],
    llm_service: LLMService,
    v2_results_path: Path,
    top_k: int,
) -> dict:
    per_question = []
    for q in questions_list:
        qid = q["id"]
        top_ranked = hybrid_rankings[qid][:top_k]
        passages = [chunks_by_id[item["chunk_id"]] for item in top_ranked]
        retrieved_cids = [p["chunk_id"] for p in passages]

        trace = build_qa_trace_from_llm(
            q["question"],
            passages,
            llm_service,
            system_prompt=system_prompt,
        )
        post_gate = trace["post_gate_qa_response"]
        ev_map = trace["evidence_map"]
        raw_out = trace["raw_model_output"]
        outcome = trace["generation_outcome"]

        post_ver = verify_qa_response(
            post_gate,
            ev_map,
            canonical_texts_by_paper=canonical_texts,
        )
        raw_ver = _verify_raw_model_output(
            raw_out,
            outcome,
            ev_map,
            canonical_texts,
        )

        mapped_spans = mappings_by_qid[qid]["mapped_spans"] if q["answerable"] else []
        ret_suff = _compute_retrieval_sufficiency(q["answerable"], mapped_spans, retrieved_cids)

        per_question.append({
            "id": qid,
            "paper_id": q["paper_id"],
            "type": q["type"],
            "answerable": q["answerable"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "retrieved_chunk_ids": retrieved_cids,
            "retrieval_sufficiency": ret_suff,
            "raw_model_output": raw_out,
            "post_gate_qa_response": post_gate,
            "generation_outcome": outcome,
            "execution_error": trace["execution_error"],
            "citation_verification": post_ver,
            "raw_output_verification": raw_ver,
            "automatic_token_f1_proxy": (
                _token_f1_against_expected(post_gate["answer"], q["expected_answer"])
                if q["answerable"] and not post_gate["insufficient_evidence"]
                else 0.0
            ),
            "raw_automatic_token_f1_proxy": (
                _token_f1_against_expected(raw_out, q["expected_answer"])
                if q["answerable"] and raw_out and outcome != "model_explicitly_abstained"
                else 0.0
            ),
        })

    summary = _summarize_arm(
        arm_name=arm_name,
        prompt_version=prompt_version,
        system_prompt=system_prompt,
        llm_service=llm_service,
        v2_results_path=v2_results_path,
        top_k=top_k,
        rows=per_question,
    )
    return {"summary": summary, "per_question": per_question}


_GATE_REJECTED_OUTCOMES = frozenset({
    "rejected_missing_citations",
    "rejected_invalid_evidence_ids",
})


def classify_outcome_transition(row_a: dict, row_b: dict) -> str:
    """
    Classify A/B outcome transitions without treating gate-rejected unanswerable
    responses or execution errors as successful model abstentions, and without
    claiming semantic correctness from citation-gate passage alone.
    """
    a_out = row_a["generation_outcome"]
    b_out = row_b["generation_outcome"]

    if a_out == "execution_error" and b_out == "execution_error":
        return "both_arms_execution_errors"
    if a_out == "execution_error" or b_out == "execution_error":
        return "execution_error_transition"

    if row_a["answerable"]:
        a_cited = a_out == "answered_with_citations"
        b_cited = b_out == "answered_with_citations"
        if not a_cited and b_cited:
            return "citation_compliance_improved"
        if a_cited and not b_cited:
            return "citation_compliance_regressed"
        if a_cited and b_cited:
            return "both_arms_valid_cited_answers"
        if a_out in _GATE_REJECTED_OUTCOMES and b_out in _GATE_REJECTED_OUTCOMES:
            return "both_arms_failed_citation_validation"
        return "both_arms_abstained_or_rejected"

    # Unanswerable questions: distinguish explicit model abstention from gate rejection
    a_abs = a_out == "model_explicitly_abstained"
    b_abs = b_out == "model_explicitly_abstained"
    if not a_abs and b_abs:
        return "model_abstention_improved"
    if a_abs and not b_abs:
        return "model_abstention_regressed"
    if a_abs and b_abs:
        return "both_arms_explicitly_abstained"
    if a_out == "answered_with_citations" and b_out == "answered_with_citations":
        return "both_arms_false_answers"
    if a_out in _GATE_REJECTED_OUTCOMES and b_out in _GATE_REJECTED_OUTCOMES:
        return "both_arms_failed_citation_validation"
    return "unanswerable_mixed_non_abstention"


def build_ablation_comparison(arm_a: dict, arm_b: dict) -> dict:
    a_by_id = {r["id"]: r for r in arm_a["per_question"]}
    b_by_id = {r["id"]: r for r in arm_b["per_question"]}

    transition_groups: dict[str, list[str]] = {
        "citation_compliance_improved": [],
        "citation_compliance_regressed": [],
        "model_abstention_improved": [],
        "model_abstention_regressed": [],
        "both_arms_valid_cited_answers": [],
        "both_arms_explicitly_abstained": [],
        "both_arms_failed_citation_validation": [],
        "both_arms_abstained_or_rejected": [],
        "both_arms_false_answers": [],
        "unanswerable_mixed_non_abstention": [],
        "both_arms_execution_errors": [],
        "execution_error_transition": [],
    }
    v2_rejected_by_gate = []
    v2_unanswerable_false_answers = []
    per_question_diff = []

    for r_a in arm_a["per_question"]:
        qid = r_a["id"]
        r_b = b_by_id[qid]
        transition = classify_outcome_transition(r_a, r_b)
        transition_groups.setdefault(transition, []).append(qid)

        if r_b["generation_outcome"] in _GATE_REJECTED_OUTCOMES:
            v2_rejected_by_gate.append(qid)
        if not r_b["answerable"] and r_b["generation_outcome"] == "answered_with_citations":
            v2_unanswerable_false_answers.append(qid)

        per_question_diff.append({
            "id": qid,
            "paper_id": r_a["paper_id"],
            "type": r_a["type"],
            "answerable": r_a["answerable"],
            "retrieval_sufficiency": r_a["retrieval_sufficiency"]["status"],
            "arm_a_outcome": r_a["generation_outcome"],
            "arm_b_outcome": r_b["generation_outcome"],
            "arm_a_claims_supported": (
                f"{r_a['citation_verification']['n_supported_claims']}/{r_a['citation_verification']['n_claims']}"
                if r_a["citation_verification"]["verification_status"] != "not_applicable"
                else "not_applicable"
            ),
            "arm_b_claims_supported": (
                f"{r_b['citation_verification']['n_supported_claims']}/{r_b['citation_verification']['n_claims']}"
                if r_b["citation_verification"]["verification_status"] != "not_applicable"
                else "not_applicable"
            ),
            "arm_a_token_f1_proxy": r_a["automatic_token_f1_proxy"],
            "arm_b_token_f1_proxy": r_b["automatic_token_f1_proxy"],
            "outcome_transition": transition,
        })

    spotlight = {}
    for qid in SPOTLIGHT_QIDS:
        r_a = a_by_id[qid]
        r_b = b_by_id[qid]
        spotlight[qid] = {
            "question": r_a["question"],
            "answerable": r_a["answerable"],
            "type": r_a["type"],
            "retrieval_sufficiency": r_a["retrieval_sufficiency"]["status"],
            "arm_a_outcome": r_a["generation_outcome"],
            "arm_b_outcome": r_b["generation_outcome"],
            "outcome_transition": classify_outcome_transition(r_a, r_b),
            "arm_a_verification": r_a["citation_verification"],
            "arm_b_verification": r_b["citation_verification"],
            "arm_a_raw_output": r_a["raw_model_output"],
            "arm_b_raw_output": r_b["raw_model_output"],
        }

    return {
        "arm_a_summary": arm_a["summary"],
        "arm_b_summary": arm_b["summary"],
        "outcome_transitions": transition_groups,
        "v2_rejected_by_citation_gate": v2_rejected_by_gate,
        "v2_unanswerable_false_answers": v2_unanswerable_false_answers,
        "spotlight_cases": spotlight,
        "per_question": per_question_diff,
        "note": (
            "Passing citation validation does not establish semantic correctness. "
            "Token-F1 and lexical overlap are automatic proxies only."
        ),
    }


def _render_comparison_markdown(comp: dict) -> str:
    sa = comp["arm_a_summary"]
    sb = comp["arm_b_summary"]
    lines = [
        "# Controlled QA Prompt Ablation Comparison (Arm A: v1 vs. Arm B: v2)",
        "",
        f"- **Model:** `{sa['model']}` (`{sa['generation_options']}`)",
        f"- **Retrieval:** `{sa['retrieval_source']}` (`hybrid_rrf@{sa['retrieval_top_k']}`)",
        f"- **Arm A Prompt:** `{sa['prompt_version']}` (`sha256:{sa['prompt_sha256'][:12]}...`)",
        f"- **Arm B Prompt:** `{sb['prompt_version']}` (`sha256:{sb['prompt_sha256'][:12]}...`)",
        "",
        "> **Proxy Disclaimer:** `automatic_token_f1_proxy` and `heuristic_low_evidence_overlap` are lexical proxies only, not semantic correctness or semantic entailment measurements.",
        "",
        "## 1. Side-by-Side Metrics (Corrected Semantics)",
        "",
        "| Metric | Arm A (`v1`) | Arm B (`v2`) |",
        "|---|---:|---:|",
        f"| Genuine model abstentions (total: answerable + unanswerable) | {sa['answer_behavior']['genuine_model_abstentions_total']} ({sa['answer_behavior']['answerable_genuine_model_abstentions']}+{sa['answer_behavior']['unanswerable_genuine_model_abstentions']}) | {sb['answer_behavior']['genuine_model_abstentions_total']} ({sb['answer_behavior']['answerable_genuine_model_abstentions']}+{sb['answer_behavior']['unanswerable_genuine_model_abstentions']}) |",
        f"| System fallback abstentions / gate-rejected (total) | {sa['answer_behavior']['system_fallback_abstentions_gate_rejected_total']} | {sb['answer_behavior']['system_fallback_abstentions_gate_rejected_total']} |",
        f"| Answers passed citation gate (answerable + unanswerable) | {sa['answer_behavior']['answers_passed_citation_gate_total']} ({sa['answer_behavior']['answerable_answered_with_citations']}+{sa['answer_behavior']['unanswerable_false_answers']}) | {sb['answer_behavior']['answers_passed_citation_gate_total']} ({sb['answer_behavior']['answerable_answered_with_citations']}+{sb['answer_behavior']['unanswerable_false_answers']}) |",
        f"| Answerable answered with citations | {sa['answer_behavior']['answerable_answered_with_citations']}/50 | {sb['answer_behavior']['answerable_answered_with_citations']}/50 |",
        f"| Answerable genuine model abstentions | {sa['answer_behavior']['answerable_genuine_model_abstentions']}/50 | {sb['answer_behavior']['answerable_genuine_model_abstentions']}/50 |",
        f"| Answerable rejected by citation gate | {sa['answer_behavior']['answerable_system_fallback_abstentions']}/50 | {sb['answer_behavior']['answerable_system_fallback_abstentions']}/50 |",
        f"| Unanswerable genuine model abstentions | {sa['answer_behavior']['unanswerable_genuine_model_abstentions']}/10 | {sb['answer_behavior']['unanswerable_genuine_model_abstentions']}/10 |",
        f"| Unanswerable gate-rejected (unverified raw output) | {sa['answer_behavior']['unanswerable_gate_rejected_unverified']}/10 | {sb['answer_behavior']['unanswerable_gate_rejected_unverified']}/10 |",
        f"| Unanswerable false answers | {sa['answer_behavior']['unanswerable_false_answers']}/10 | {sb['answer_behavior']['unanswerable_false_answers']}/10 |",
        f"| Execution errors | {sa['answer_behavior']['execution_errors_total']} | {sb['answer_behavior']['execution_errors_total']} |",
        f"| Raw claims with valid inline citations / total | {sa['citation_behavior']['raw_claims_with_valid_inline_citations']}/{sa['citation_behavior']['raw_claims_total']} | {sb['citation_behavior']['raw_claims_with_valid_inline_citations']}/{sb['citation_behavior']['raw_claims_total']} |",
        f"| Raw claims missing citations | {sa['citation_behavior']['raw_claims_missing_citations']} | {sb['citation_behavior']['raw_claims_missing_citations']} |",
        f"| Raw claims with invalid evidence IDs | {sa['citation_behavior']['raw_claims_invalid_evidence_ids']} | {sb['citation_behavior']['raw_claims_invalid_evidence_ids']} |",
        f"| Post-gate answered: all claims supported | {sa['citation_behavior']['post_gate_answered_all_claims_supported']} | {sb['citation_behavior']['post_gate_answered_all_claims_supported']} |",
        f"| Post-gate answered: all claims structurally supported | {sa['citation_behavior']['post_gate_answered_all_claims_structurally_supported']} | {sb['citation_behavior']['post_gate_answered_all_claims_structurally_supported']} |",
        f"| Unsupported numerical values (post-gate / raw) | {sa['evidence_grounding']['unsupported_numerical_values_post_gate']} / {sa['evidence_grounding']['unsupported_numerical_values_raw']} | {sb['evidence_grounding']['unsupported_numerical_values_post_gate']} / {sb['evidence_grounding']['unsupported_numerical_values_raw']} |",
        f"| Fabricated quotations (post-gate / raw) | {sa['evidence_grounding']['fabricated_quotations_post_gate']} / {sa['evidence_grounding']['fabricated_quotations_raw']} | {sb['evidence_grounding']['fabricated_quotations_post_gate']} / {sb['evidence_grounding']['fabricated_quotations_raw']} |",
        f"| Quotes in canonical / retrieved / cited (raw) | {sa['evidence_grounding']['quotes_in_canonical_raw']} / {sa['evidence_grounding']['quotes_in_retrieved_raw']} / {sa['evidence_grounding']['quotes_in_cited_raw']} (of {sa['evidence_grounding']['quotes_total_raw']}) | {sb['evidence_grounding']['quotes_in_canonical_raw']} / {sb['evidence_grounding']['quotes_in_retrieved_raw']} / {sb['evidence_grounding']['quotes_in_cited_raw']} (of {sb['evidence_grounding']['quotes_total_raw']}) |",
        f"| Mean token-F1 proxy (answerable, post-gate) | {sa['answer_quality_proxies']['mean_token_f1_proxy_answerable']:.4f} | {sb['answer_quality_proxies']['mean_token_f1_proxy_answerable']:.4f} |",
        "",
        "## 2. Explicit Outcome Transitions (Arm A -> Arm B)",
        "",
    ]
    for tr_name, qids in comp["outcome_transitions"].items():
        if qids:
            lines.append(f"- **`{tr_name}` (`{len(qids)}`):** {qids}")
    lines.extend([
        f"- **`v2_rejected_by_citation_gate` (`{len(comp['v2_rejected_by_citation_gate'])}`):** {comp['v2_rejected_by_citation_gate']}",
        f"- **`v2_unanswerable_false_answers` (`{len(comp['v2_unanswerable_false_answers'])}`):** {comp['v2_unanswerable_false_answers']}",
        "",
        "## 3. Diagnostic Spotlight Cases",
        "",
        "| Question ID | Answerable | Arm A Outcome | Arm B Outcome | Transition | Arm A Claims Sup | Arm B Claims Sup |",
        "|---|---|---|---|---|---|---|",
    ])
    by_qid = {r["id"]: r for r in comp["per_question"]}
    for qid in SPOTLIGHT_QIDS:
        r = by_qid[qid]
        lines.append(
            f"| `{qid}` | `{r['answerable']}` | `{r['arm_a_outcome']}` | `{r['arm_b_outcome']}` | "
            f"`{r['outcome_transition']}` | {r['arm_a_claims_supported']} | {r['arm_b_claims_supported']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_qa_prompt_ablation(
    v2_results_path: str | Path = DEFAULT_V2_RESULTS,
    out_dir: str | Path = DEFAULT_ABLATION_OUT_DIR,
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
    llm_a: LLMService | None = None,
    llm_b: LLMService | None = None,
    top_k: int = 8,
    test_results_note: str = "Not recorded",
) -> dict:
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_path}")

    paper_paths = sorted(glob.glob("benchmark/papers/*.json"))
    val_errors, _ = validate_files(paper_paths, pilot=False)
    if val_errors:
        raise ValueError(f"Annotation validation failed: {val_errors}")

    v2_path = Path(v2_results_path)
    v2_data = json.loads(v2_path.read_text(encoding="utf-8"))
    hybrid_rankings = v2_data["rankings"]["hybrid_rrf"]
    mappings_by_qid = {m["id"]: m for m in v2_data["gold_chunk_mappings"]}

    chunks_by_id: dict[str, dict] = {}
    canonical_texts: dict[str, str] = {}
    questions_list: list[dict] = []

    for jp in paper_paths:
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        canonical_texts[pid] = read_canonical_text(pdata["extracted_text_path"])
        pdf_path = resolve_pdf_for_paper(pid, Path(pdf_dir))
        _, pchunks = build_paper_chunks_v2(pid, pdf_path)
        for c in pchunks:
            chunks_by_id[c["chunk_id"]] = c
        for q in pdata["questions"]:
            questions_list.append({**q, "paper_id": pid})

    if len(questions_list) != 60:
        raise AssertionError(f"Expected 60 questions, found {len(questions_list)}")

    svc_a = llm_a if llm_a is not None else LLMService(model="qwen2.5:3b")
    svc_b = llm_b if llm_b is not None else LLMService(model="qwen2.5:3b")

    # Execute sequentially: Arm A first, then Arm B
    arm_a = _evaluate_arm(
        arm_name="arm_a",
        prompt_version=ARM_A_PROMPT_VERSION,
        system_prompt=QA_SYSTEM_PROMPT,
        questions_list=questions_list,
        hybrid_rankings=hybrid_rankings,
        mappings_by_qid=mappings_by_qid,
        chunks_by_id=chunks_by_id,
        canonical_texts=canonical_texts,
        llm_service=svc_a,
        v2_results_path=v2_path,
        top_k=top_k,
    )
    arm_b = _evaluate_arm(
        arm_name="arm_b",
        prompt_version=ARM_B_PROMPT_VERSION,
        system_prompt=QA_SYSTEM_PROMPT_v2,
        questions_list=questions_list,
        hybrid_rankings=hybrid_rankings,
        mappings_by_qid=mappings_by_qid,
        chunks_by_id=chunks_by_id,
        canonical_texts=canonical_texts,
        llm_service=svc_b,
        v2_results_path=v2_path,
        top_k=top_k,
    )

    comparison = build_ablation_comparison(arm_a, arm_b)
    comp_md = _render_comparison_markdown(comparison)

    metadata = {
        "experiment_type": "qa_generation_prompt_ablation",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "model": getattr(svc_a, "model", "unknown"),
        "generation_options": getattr(svc_a, "options", {}),
        "retrieval_source": str(v2_path).replace("\\", "/"),
        "retrieval_top_k": top_k,
        "arms": {
            "arm_a": {
                "prompt_version": ARM_A_PROMPT_VERSION,
                "prompt_sha256": _sha256_text(QA_SYSTEM_PROMPT),
                "prompt_text": QA_SYSTEM_PROMPT,
                "execution_errors": arm_a["summary"]["answer_behavior"]["execution_errors_total"],
            },
            "arm_b": {
                "prompt_version": ARM_B_PROMPT_VERSION,
                "prompt_sha256": _sha256_text(QA_SYSTEM_PROMPT_v2),
                "prompt_text": QA_SYSTEM_PROMPT_v2,
                "execution_errors": arm_b["summary"]["answer_behavior"]["execution_errors_total"],
            },
        },
        "retrieved_chunk_ids_by_question": {
            r["id"]: r["retrieved_chunk_ids"] for r in arm_a["per_question"]
        },
        "test_results": test_results_note,
    }

    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "arm_a_results.json").write_text(
        json.dumps(arm_a, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "arm_b_results.json").write_text(
        json.dumps(arm_b, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "comparison.md").write_text(comp_md, encoding="utf-8")
    (out_path / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "out_dir": str(out_path),
        "arm_a_summary": arm_a["summary"],
        "arm_b_summary": arm_b["summary"],
        "comparison": comparison,
    }


if __name__ == "__main__":
    res = run_qa_prompt_ablation()
    print("ARM A:", json.dumps(res["arm_a_summary"]["answer_behavior"], indent=2))
    print("ARM B:", json.dumps(res["arm_b_summary"]["answer_behavior"], indent=2))
