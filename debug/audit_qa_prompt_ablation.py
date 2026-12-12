"""
Read-only QA A/B Evaluation Integrity Audit V2 (debug/audit_qa_prompt_ablation.py).

Re-evaluates existing raw outputs from:
  benchmark/outputs/qa_generation_prompt_ablation_20261209/arm_a_results.json
  benchmark/outputs/qa_generation_prompt_ablation_20261209/arm_b_results.json

Adds audit-level abstention classification (`clean_explicit_abstention`,
`abstention_with_trailing_citations`, `substantive_answer`,
`non_abstention_unverified`, `execution_error`), corrected summary metrics
and transitions, and an evidence-complete human-review queue under:
  benchmark/outputs/qa_generation_prompt_ablation_audit_v2_20261209/

Makes NO new LLM calls and preserves all original A/B and audit-v1 directories.
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from debug.qa_citation_verifier import EVIDENCE_REF_RE, verify_qa_response
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2
from debug.run_qa_generation_eval import DEFAULT_PDF_DIR
from debug.run_qa_prompt_ablation import (
    ARM_A_PROMPT_VERSION,
    ARM_B_PROMPT_VERSION,
    QA_SYSTEM_PROMPT_v2,
    SPOTLIGHT_QIDS,
    _verify_raw_model_output,
)

DEFAULT_AB_DIR = Path("benchmark/outputs/qa_generation_prompt_ablation_20261209")
DEFAULT_AUDIT_OUT_DIR = Path("benchmark/outputs/qa_generation_prompt_ablation_audit_v3_20261209")
CLASSIFIER_VERSION = "qa_abstention_classifier_v3"

_TRAILING_CITATIONS_ONLY_RE = re.compile(
    r"^[\s,;.\-\(\)]*(?:\[E\d+\][\s,;.\-\(\)]*)+$"
)
_GATE_REJECTED_OUTCOMES = frozenset({
    "rejected_missing_citations",
    "rejected_invalid_evidence_ids",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_semantic_output_kind(
    raw_output: str | None,
    execution_error: str | None = None,
) -> tuple[str, bool]:
    """
    Conservative audit-level classifier distinguishing:
      1. clean_explicit_abstention
      2. abstention_with_trailing_citations (citation_format_violation=True)
      3. substantive_answer
      4. non_abstention_unverified
      5. execution_error
    Returns (semantic_output_kind, citation_format_violation).
    """
    if execution_error is not None or raw_output is None:
        return "execution_error", False

    stripped = raw_output.strip()
    if not stripped:
        return "non_abstention_unverified", False

    if stripped == INSUFFICIENT_EVIDENCE_RESPONSE:
        return "clean_explicit_abstention", False

    if stripped.startswith(INSUFFICIENT_EVIDENCE_RESPONSE):
        tail = stripped[len(INSUFFICIENT_EVIDENCE_RESPONSE):].strip()
        if tail and _TRAILING_CITATIONS_ONLY_RE.match(tail):
            return "abstention_with_trailing_citations", True
        # Abstention prefix followed by additional substantive prose is NOT an abstention
        return "substantive_answer", False

    return "substantive_answer", False


def _build_ev_map_from_chunk_ids(
    retrieved_chunk_ids: list[str],
    chunks_by_id: dict[str, dict],
) -> dict[str, dict]:
    ev_map: dict[str, dict] = {}
    for idx, cid in enumerate(retrieved_chunk_ids, start=1):
        p = chunks_by_id[cid]
        ev_map[f"E{idx}"] = {
            "chunk_id": p["chunk_id"],
            "paper_id": p["paper_id"],
            "section": p["section"],
            "subsection": p.get("subsection"),
            "page": p["page"],
            "evidence_text": p["evidence_text"],
        }
    return ev_map


def _abstention_trailing_cit_verification() -> dict:
    """Do not count an abstention sentence with trailing [E#] as a verified factual claim."""
    return {
        "schema_valid": True,
        "schema_errors": [],
        "verification_status": "not_applicable_abstention_with_trailing_citations",
        "insufficient_evidence": True,
        "claims": [],
        "n_claims": 0,
        "n_supported_claims": 0,
        "n_structurally_supported_claims": 0,
        "n_unsupported_claims": 0,
        "n_missing_citation_claims": 0,
        "n_invalid_eid_claims": 0,
        "n_fabricated_quotes": 0,
        "n_quotes_total": 0,
        "n_quotes_in_canonical": 0,
        "n_quotes_in_retrieved": 0,
        "n_quotes_in_cited": 0,
        "n_unsupported_numbers": 0,
        "n_metadata_errors": 0,
        "n_heuristic_flagged_claims": 0,
        "all_claims_supported": None,
        "heuristic_note": "Abstention with trailing citations has no factual claims to verify.",
    }


def _summarize_audited_arm(
    arm_name: str,
    prompt_version: str,
    orig_summary: dict,
    rows: list[dict],
) -> dict:
    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]

    def _counts(subset: list[dict]) -> dict:
        return {
            "total": len(subset),
            "outputs_passed_citation_gate_total": sum(
                1 for r in subset if r["generation_outcome"] == "answered_with_citations"
            ),
            "clean_explicit_abstentions": sum(
                1 for r in subset if r["semantic_output_kind"] == "clean_explicit_abstention"
            ),
            "abstentions_with_trailing_citations": sum(
                1 for r in subset if r["semantic_output_kind"] == "abstention_with_trailing_citations"
            ),
            "substantive_answers_passed_gate": sum(
                1 for r in subset
                if r["semantic_output_kind"] == "substantive_answer"
                and r["generation_outcome"] == "answered_with_citations"
            ),
            "gate_rejected_outputs_pending_review": sum(
                1 for r in subset if r["generation_outcome"] in _GATE_REJECTED_OUTCOMES
            ),
            "execution_errors": sum(
                1 for r in subset if r["semantic_output_kind"] == "execution_error"
            ),
            "citation_format_violations": sum(
                1 for r in subset if r["citation_format_violation"]
            ),
        }

    overall = _counts(rows)
    ans_c = _counts(ans_rows)
    unans_c = _counts(unans_rows)

    return {
        "arm": arm_name,
        "prompt_version": prompt_version,
        "model": orig_summary["model"],
        "generation_options": orig_summary["generation_options"],
        "retrieval_source": orig_summary["retrieval_source"],
        "retrieval_top_k": orig_summary["retrieval_top_k"],
        "overall": overall,
        "answerable": {
            "n_answerable": len(ans_rows),
            "substantive_answers_passed_gate": ans_c["substantive_answers_passed_gate"],
            "clean_explicit_abstentions": ans_c["clean_explicit_abstentions"],
            "abstentions_with_trailing_citations": ans_c["abstentions_with_trailing_citations"],
            "gate_rejected_outputs_pending_review": ans_c["gate_rejected_outputs_pending_review"],
            "execution_errors": ans_c["execution_errors"],
        },
        "unanswerable": {
            "n_unanswerable": len(unans_rows),
            "clean_explicit_abstentions": unans_c["clean_explicit_abstentions"],
            "abstentions_with_trailing_citations": unans_c["abstentions_with_trailing_citations"],
            "gate_rejected_outputs_pending_review": unans_c["gate_rejected_outputs_pending_review"],
            "candidate_false_answer_pending_human_review": unans_c["substantive_answers_passed_gate"],
            "execution_errors": unans_c["execution_errors"],
        },
        "citation_and_grounding": {
            "raw_claims_total": sum(r["raw_output_verification"]["n_claims"] for r in rows),
            "raw_claims_with_valid_inline_citations": sum(
                r["raw_output_verification"]["n_claims"]
                - r["raw_output_verification"]["n_missing_citation_claims"]
                - r["raw_output_verification"]["n_invalid_eid_claims"]
                for r in rows
            ),
            "raw_claims_missing_citations": sum(
                r["raw_output_verification"]["n_missing_citation_claims"] for r in rows
            ),
            "post_gate_claims_total": sum(r["citation_verification"]["n_claims"] for r in rows),
            "post_gate_claims_supported": sum(
                r["citation_verification"]["n_supported_claims"] for r in rows
            ),
            "post_gate_claims_structurally_supported": sum(
                r["citation_verification"]["n_structurally_supported_claims"] for r in rows
            ),
            "unsupported_numerical_values_post_gate": sum(
                r["citation_verification"]["n_unsupported_numbers"] for r in rows
            ),
            "fabricated_quotations_post_gate": sum(
                r["citation_verification"]["n_fabricated_quotes"] for r in rows
            ),
            "fabricated_quotations_raw": sum(
                r["raw_output_verification"]["n_fabricated_quotes"] for r in rows
            ),
        },
    }


def recompute_arm_with_audit_v2(
    arm_data: dict,
    arm_name: str,
    prompt_version: str,
    chunks_by_id: dict[str, dict],
    canonical_texts: dict[str, str],
) -> dict:
    updated_rows = []
    for row in arm_data["per_question"]:
        ev_map = _build_ev_map_from_chunk_ids(row["retrieved_chunk_ids"], chunks_by_id)
        sem_kind, cit_fmt_violation = classify_semantic_output_kind(
            row["raw_model_output"], row["execution_error"]
        )

        if sem_kind == "abstention_with_trailing_citations":
            post_ver = _abstention_trailing_cit_verification()
            raw_ver = _abstention_trailing_cit_verification()
        else:
            post_ver = verify_qa_response(
                row["post_gate_qa_response"],
                ev_map,
                canonical_texts_by_paper=canonical_texts,
            )
            raw_ver = _verify_raw_model_output(
                row["raw_model_output"],
                row["generation_outcome"],
                ev_map,
                canonical_texts,
            )

        updated_rows.append({
            **row,
            "semantic_output_kind": sem_kind,
            "citation_format_violation": cit_fmt_violation,
            "citation_verification": post_ver,
            "raw_output_verification": raw_ver,
        })

    summary = _summarize_audited_arm(
        arm_name=arm_name,
        prompt_version=prompt_version,
        orig_summary=arm_data["summary"],
        rows=updated_rows,
    )
    return {"summary": summary, "per_question": updated_rows}


def classify_audited_transition(row_a: dict, row_b: dict) -> str:
    """Classify A/B transitions using both `semantic_output_kind` and `generation_outcome`."""
    a_sem = row_a["semantic_output_kind"]
    b_sem = row_b["semantic_output_kind"]
    a_out = row_a["generation_outcome"]
    b_out = row_b["generation_outcome"]

    if a_sem == "execution_error" and b_sem == "execution_error":
        return "both_arms_execution_errors"
    if a_sem == "execution_error" or b_sem == "execution_error":
        return "execution_error_transition"

    if row_a["answerable"]:
        a_ok = a_sem == "substantive_answer" and a_out == "answered_with_citations"
        b_ok = b_sem == "substantive_answer" and b_out == "answered_with_citations"
        a_abs_clean = a_sem == "clean_explicit_abstention"
        b_abs_clean = b_sem == "clean_explicit_abstention"
        b_abs_trailing = b_sem == "abstention_with_trailing_citations"

        if b_abs_trailing:
            return "answerable_abstention_with_citation_violation"
        if not a_ok and b_ok:
            return "citation_compliance_improved"
        if a_ok and not b_ok:
            if b_abs_clean:
                return "answerable_abstention_regressed"
            return "citation_compliance_regressed"
        if a_ok and b_ok:
            return "both_arms_substantive_cited_answers"
        if a_abs_clean and b_abs_clean:
            return "both_arms_clean_explicit_abstentions"
        if a_out in _GATE_REJECTED_OUTCOMES and b_out in _GATE_REJECTED_OUTCOMES:
            return "both_arms_failed_citation_validation"
        return "both_arms_abstained_or_rejected"

    # Unanswerable
    _abs_kinds = {"clean_explicit_abstention", "abstention_with_trailing_citations"}
    a_abs = a_sem in _abs_kinds
    b_abs = b_sem in _abs_kinds
    if not a_abs and b_abs:
        if b_sem == "abstention_with_trailing_citations":
            return "abstention_improved_with_citation_format_violation"
        return "model_abstention_improved"
    if a_abs and not b_abs:
        return "model_abstention_regressed"
    if a_abs and b_abs:
        if (
            a_sem == "abstention_with_trailing_citations"
            or b_sem == "abstention_with_trailing_citations"
        ):
            return "both_arms_abstained_with_citation_format_violation"
        return "both_arms_clean_explicit_abstention"
    if (
        a_sem == "substantive_answer"
        and a_out == "answered_with_citations"
        and b_sem == "substantive_answer"
        and b_out == "answered_with_citations"
    ):
        return "both_arms_candidate_false_answers_pending_review"
    if a_out in _GATE_REJECTED_OUTCOMES and b_out in _GATE_REJECTED_OUTCOMES:
        return "both_arms_failed_citation_validation"
    return "unanswerable_mixed_non_abstention"


def build_audited_comparison(arm_a: dict, arm_b: dict) -> dict:
    a_by_id = {r["id"]: r for r in arm_a["per_question"]}
    b_by_id = {r["id"]: r for r in arm_b["per_question"]}

    transitions: dict[str, list[str]] = {}
    v2_rejected_by_gate = []
    v2_candidate_false_answers = []
    per_question_diff = []

    for r_a in arm_a["per_question"]:
        qid = r_a["id"]
        r_b = b_by_id[qid]
        tr = classify_audited_transition(r_a, r_b)
        transitions.setdefault(tr, []).append(qid)

        if r_b["generation_outcome"] in _GATE_REJECTED_OUTCOMES:
            v2_rejected_by_gate.append(qid)
        if (
            not r_b["answerable"]
            and r_b["semantic_output_kind"] == "substantive_answer"
            and r_b["generation_outcome"] == "answered_with_citations"
        ):
            v2_candidate_false_answers.append(qid)

        per_question_diff.append({
            "id": qid,
            "paper_id": r_a["paper_id"],
            "type": r_a["type"],
            "answerable": r_a["answerable"],
            "retrieval_sufficiency": r_a["retrieval_sufficiency"]["status"],
            "arm_a_outcome": r_a["generation_outcome"],
            "arm_a_semantic_output_kind": r_a["semantic_output_kind"],
            "arm_a_citation_format_violation": r_a["citation_format_violation"],
            "arm_b_outcome": r_b["generation_outcome"],
            "arm_b_semantic_output_kind": r_b["semantic_output_kind"],
            "arm_b_citation_format_violation": r_b["citation_format_violation"],
            "outcome_transition": tr,
        })

    spotlight = {}
    for qid in SPOTLIGHT_QIDS:
        r_a = a_by_id[qid]
        r_b = b_by_id[qid]
        spotlight[qid] = {
            "question": r_a["question"],
            "answerable": r_a["answerable"],
            "arm_a_outcome": r_a["generation_outcome"],
            "arm_a_semantic_output_kind": r_a["semantic_output_kind"],
            "arm_a_citation_format_violation": r_a["citation_format_violation"],
            "arm_b_outcome": r_b["generation_outcome"],
            "arm_b_semantic_output_kind": r_b["semantic_output_kind"],
            "arm_b_citation_format_violation": r_b["citation_format_violation"],
            "outcome_transition": classify_audited_transition(r_a, r_b),
            "arm_a_raw_output": r_a["raw_model_output"],
            "arm_b_raw_output": r_b["raw_model_output"],
        }

    return {
        "arm_a_summary": arm_a["summary"],
        "arm_b_summary": arm_b["summary"],
        "outcome_transitions": transitions,
        "v2_rejected_by_citation_gate": v2_rejected_by_gate,
        "v2_candidate_false_answers_pending_human_review": v2_candidate_false_answers,
        "spotlight_cases": spotlight,
        "per_question": per_question_diff,
        "note": (
            "Gate passage does not establish semantic correctness. Substantive answers "
            "to unanswerable questions are labeled candidate_false_answer_pending_human_review "
            "until manually reviewed."
        ),
    }


def _render_audited_comparison_md(comp: dict) -> str:
    sa = comp["arm_a_summary"]
    sb = comp["arm_b_summary"]
    oa, ob = sa["overall"], sb["overall"]
    aa, ab = sa["answerable"], sb["answerable"]
    ua, ub = sa["unanswerable"], sb["unanswerable"]
    ca, cb = sa["citation_and_grounding"], sb["citation_and_grounding"]

    lines = [
        "# QA A/B Evaluation Integrity Audit V2 (Corrected Abstention Classification)",
        "",
        f"- **Model:** `{sa['model']}` (`{sa['generation_options']}`)",
        f"- **Retrieval:** `{sa['retrieval_source']}` (`hybrid_rrf@{sa['retrieval_top_k']}`)",
        "",
        "## 1. Side-by-Side Metrics (Audit V2)",
        "",
        "| Metric | Arm A (`v1`) | Arm B (`v2`) |",
        "|---|---:|---:|",
        f"| `outputs_passed_citation_gate_total` | {oa['outputs_passed_citation_gate_total']}/60 | {ob['outputs_passed_citation_gate_total']}/60 |",
        f"| `substantive_answers_passed_gate` (overall) | {oa['substantive_answers_passed_gate']}/60 | {ob['substantive_answers_passed_gate']}/60 |",
        f"| `clean_explicit_abstentions` (overall) | {oa['clean_explicit_abstentions']}/60 | {ob['clean_explicit_abstentions']}/60 |",
        f"| `abstentions_with_trailing_citations` (overall) | {oa['abstentions_with_trailing_citations']}/60 | {ob['abstentions_with_trailing_citations']}/60 |",
        f"| `gate_rejected_outputs_pending_review` (overall) | {oa['gate_rejected_outputs_pending_review']}/60 | {ob['gate_rejected_outputs_pending_review']}/60 |",
        f"| `execution_errors` | {oa['execution_errors']} | {ob['execution_errors']} |",
        f"| Answerable: `substantive_answers_passed_gate` | {aa['substantive_answers_passed_gate']}/50 | {ab['substantive_answers_passed_gate']}/50 |",
        f"| Answerable: `clean_explicit_abstentions` | {aa['clean_explicit_abstentions']}/50 | {ab['clean_explicit_abstentions']}/50 |",
        f"| Answerable: `gate_rejected_outputs_pending_review` | {aa['gate_rejected_outputs_pending_review']}/50 | {ab['gate_rejected_outputs_pending_review']}/50 |",
        f"| Unanswerable: `clean_explicit_abstentions` | {ua['clean_explicit_abstentions']}/10 | {ub['clean_explicit_abstentions']}/10 |",
        f"| Unanswerable: `abstentions_with_trailing_citations` | {ua['abstentions_with_trailing_citations']}/10 | {ub['abstentions_with_trailing_citations']}/10 |",
        f"| Unanswerable: `gate_rejected_outputs_pending_review` | {ua['gate_rejected_outputs_pending_review']}/10 | {ub['gate_rejected_outputs_pending_review']}/10 |",
        f"| Unanswerable: `candidate_false_answer_pending_human_review` | {ua['candidate_false_answer_pending_human_review']}/10 | {ub['candidate_false_answer_pending_human_review']}/10 |",
        f"| Raw claims with valid inline citations / total | {ca['raw_claims_with_valid_inline_citations']}/{ca['raw_claims_total']} | {cb['raw_claims_with_valid_inline_citations']}/{cb['raw_claims_total']} |",
        f"| Post-gate claims supported / total | {ca['post_gate_claims_supported']}/{ca['post_gate_claims_total']} | {cb['post_gate_claims_supported']}/{cb['post_gate_claims_total']} |",
        "",
        "## 2. Explicit Outcome Transitions",
        "",
    ]
    for tr_name, qids in comp["outcome_transitions"].items():
        lines.append(f"- **`{tr_name}` (`{len(qids)}`):** {qids}")
    lines.extend([
        f"- **`v2_candidate_false_answers_pending_human_review` (`{len(comp['v2_candidate_false_answers_pending_human_review'])}`):** {comp['v2_candidate_false_answers_pending_human_review']}",
        "",
        "## 3. Diagnostic Spotlight Cases",
        "",
        "| Question ID | Answerable | Arm A (`outcome` / `semantic_kind`) | Arm B (`outcome` / `semantic_kind`) | Transition |",
        "|---|---|---|---|---|",
    ])
    for qid in SPOTLIGHT_QIDS:
        sp = comp["spotlight_cases"][qid]
        lines.append(
            f"| `{qid}` | `{sp['answerable']}` | `{sp['arm_a_outcome']}` / `{sp['arm_a_semantic_output_kind']}` | "
            f"`{sp['arm_b_outcome']}` / `{sp['arm_b_semantic_output_kind']}` | `{sp['outcome_transition']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def build_human_review_queue(
    arm_a: dict,
    arm_b: dict,
    chunks_by_id: dict[str, dict],
) -> list[dict]:
    """
    Build an evidence-complete review queue containing:
      - All 20 unanswerable-question responses across both arms
      - All answerable responses that passed the citation gate in either arm
      - Every answerable question where either arm produced clean_explicit_abstention
        or abstention_with_trailing_citations (represented as two separate records,
        one per arm).
    """
    ans_abstention_qids: set[str] = set()
    for arm_data in (arm_a, arm_b):
        for r in arm_data["per_question"]:
            if not r["answerable"]:
                continue
            sem = r.get("semantic_output_kind")
            if sem is None:
                sem, _ = classify_semantic_output_kind(
                    r.get("raw_model_output"), r.get("execution_error")
                )
            if sem in {"clean_explicit_abstention", "abstention_with_trailing_citations"}:
                ans_abstention_qids.add(r["id"])

    queue = []
    for arm_label, arm_data in [("arm_a", arm_a), ("arm_b", arm_b)]:
        for row in arm_data["per_question"]:
            include = (
                (not row["answerable"])
                or (row["answerable"] and row["generation_outcome"] == "answered_with_citations")
                or (row["id"] in ans_abstention_qids)
            )
            if not include:
                continue

            ev_map = _build_ev_map_from_chunk_ids(row["retrieved_chunk_ids"], chunks_by_id)
            retrieved_blocks = [
                f"[{eid}] ({ev['paper_id']}, {ev['section']}, p.{ev['page']}): {ev['evidence_text']}"
                for eid, ev in ev_map.items()
            ]
            raw_out = row["raw_model_output"] or ""
            raw_ref_eids = list(dict.fromkeys(f"E{m}" for m in EVIDENCE_REF_RE.findall(raw_out)))
            post_gate_eids = [c["evidence_id"] for c in row["post_gate_qa_response"].get("citations", [])]
            post_gate_texts = [
                f"[{eid}] ({ev_map[eid]['paper_id']}, {ev_map[eid]['section']}, p.{ev_map[eid]['page']}): {ev_map[eid]['evidence_text']}"
                for eid in post_gate_eids
                if eid in ev_map
            ]
            claims_list = [
                f"C{c['claim_index']}: {c['claim']} (cited={c['cited_evidence_ids']}, structural_failures={c['structural_failure_reasons']})"
                for c in row["raw_output_verification"].get("claims", [])
            ]

            sem_kind = row.get("semantic_output_kind")
            if sem_kind is None:
                sem_kind, cit_viol = classify_semantic_output_kind(
                    row["raw_model_output"], row.get("execution_error")
                )
            else:
                cit_viol = bool(row.get("citation_format_violation", False))

            queue.append({
                "review_id": f"{arm_label}_{row['id']}",
                "arm": arm_label,
                "question_id": row["id"],
                "paper_id": row["paper_id"],
                "question_type": row["type"],
                "answerable": row["answerable"],
                "generation_outcome": row["generation_outcome"],
                "semantic_output_kind": sem_kind,
                "citation_format_violation": cit_viol,
                "retrieval_sufficiency": row["retrieval_sufficiency"]["status"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "raw_model_output": raw_out,
                "claims": "\n".join(claims_list),
                "raw_referenced_evidence_ids": ", ".join(raw_ref_eids),
                "post_gate_cited_evidence_ids": ", ".join(post_gate_eids),
                "post_gate_cited_evidence_text": "\n\n".join(post_gate_texts),
                "retrieved_evidence_text": "\n\n".join(retrieved_blocks),
                "semantically_correct": "",
                "supported_by_cited_evidence": "",
                "correct_citation": "",
                "unsupported_or_fabricated_content": "",
                "correct_abstention_decision": "",
                "reviewer_notes": "",
            })
    return queue


def _render_human_review_markdown(queue: list[dict]) -> str:
    lines = [
        "# Human Review Queue V2 — Evidence-Complete Audit",
        "",
        f"- **Total review items:** `{len(queue)}` (all 20 unanswerable responses across Arm A/B + all answerable responses passing the citation gate)",
        "- **Instructions:** Record manual judgments in `human_review_queue.csv`. Do not use an LLM judge.",
        "",
    ]
    for item in queue:
        lines.extend([
            f"## `{item['review_id']}` (`answerable={item['answerable']}`, `outcome={item['generation_outcome']}`, `semantic_kind={item['semantic_output_kind']}`, `citation_format_violation={item['citation_format_violation']}`)",
            "",
            f"- **Question:** {item['question']}",
            f"- **Expected Answer:** {item['expected_answer']}",
            f"- **Raw Referenced IDs:** `{item['raw_referenced_evidence_ids'] or 'none'}`",
            f"- **Post-Gate Cited IDs:** `{item['post_gate_cited_evidence_ids'] or 'none'}`",
            f"- **Raw Model Output:** {item['raw_model_output']}",
            "",
            "### Retrieved Evidence Context (E1-E8)",
            "",
            item["retrieved_evidence_text"],
            "",
            "**Reviewer Fields:** `semantically_correct=` | `supported_by_cited_evidence=` | `correct_citation=` | `unsupported_or_fabricated_content=` | `correct_abstention_decision=`",
            "",
        ])
    return "\n".join(lines)


def run_qa_ablation_audit(
    ab_dir: str | Path = DEFAULT_AB_DIR,
    out_dir: str | Path = DEFAULT_AUDIT_OUT_DIR,
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
) -> dict:
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit output directory: {out_path}")

    ab_path = Path(ab_dir)
    arm_a_path = ab_path / "arm_a_results.json"
    arm_b_path = ab_path / "arm_b_results.json"
    comp_in_path = ab_path / "comparison.json"

    arm_a_raw = json.loads(arm_a_path.read_text(encoding="utf-8"))
    arm_b_raw = json.loads(arm_b_path.read_text(encoding="utf-8"))

    paper_paths = sorted(glob.glob("benchmark/papers/*.json"))
    chunks_by_id: dict[str, dict] = {}
    canonical_texts: dict[str, str] = {}
    for jp in paper_paths:
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        canonical_texts[pid] = read_canonical_text(pdata["extracted_text_path"])
        pdf_path = resolve_pdf_for_paper(pid, Path(pdf_dir))
        _, pchunks = build_paper_chunks_v2(pid, pdf_path)
        for c in pchunks:
            chunks_by_id[c["chunk_id"]] = c

    arm_a = recompute_arm_with_audit_v2(
        arm_a_raw, "arm_a", ARM_A_PROMPT_VERSION, chunks_by_id, canonical_texts
    )
    arm_b = recompute_arm_with_audit_v2(
        arm_b_raw, "arm_b", ARM_B_PROMPT_VERSION, chunks_by_id, canonical_texts
    )

    corrected_comp = build_audited_comparison(arm_a, arm_b)
    corrected_md = _render_audited_comparison_md(corrected_comp)
    review_queue = build_human_review_queue(arm_a, arm_b, chunks_by_id)
    review_md = _render_human_review_markdown(review_queue)

    audit_metadata = {
        "audit_type": "qa_generation_prompt_ablation_audit_v3",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "classifier_version": CLASSIFIER_VERSION,
        "classifier_rules": [
            "clean_explicit_abstention: raw_output.strip() == INSUFFICIENT_EVIDENCE_RESPONSE",
            "abstention_with_trailing_citations: starts with INSUFFICIENT_EVIDENCE_RESPONSE followed only by [E#] tokens/whitespace/punctuation",
            "substantive_answer: any other non-empty raw text (including abstention prefix followed by prose)",
            "non_abstention_unverified: empty raw text",
            "execution_error: execution_error is not None or raw_model_output is None",
        ],
        "no_llm_calls_made": True,
        "n_review_rows": len(review_queue),
        "inputs": {
            "arm_a_results": {
                "path": str(arm_a_path).replace("\\", "/"),
                "sha256": _sha256_file(arm_a_path),
            },
            "arm_b_results": {
                "path": str(arm_b_path).replace("\\", "/"),
                "sha256": _sha256_file(arm_b_path),
            },
            "comparison_json": {
                "path": str(comp_in_path).replace("\\", "/"),
                "sha256": _sha256_file(comp_in_path) if comp_in_path.exists() else None,
            },
        },
    }

    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "corrected_comparison.json").write_text(
        json.dumps(corrected_comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "corrected_comparison.md").write_text(corrected_md, encoding="utf-8")

    csv_fields = list(review_queue[0].keys()) if review_queue else []
    with (out_path / "human_review_queue.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(review_queue)

    (out_path / "human_review_queue.md").write_text(review_md, encoding="utf-8")
    (out_path / "audit_metadata.json").write_text(
        json.dumps(audit_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "out_dir": str(out_path),
        "n_review_items": len(review_queue),
        "corrected_comparison": corrected_comp,
    }


if __name__ == "__main__":
    res = run_qa_ablation_audit()
    print("AUDIT_V2_OUT_DIR:", res["out_dir"], "REVIEW_ITEMS:", res["n_review_items"])
    print("TRANSITIONS:", {k: len(v) for k, v in res["corrected_comparison"]["outcome_transitions"].items()})
