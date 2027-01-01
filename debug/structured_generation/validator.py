"""
Application-Side Structured Output Validator & Citation Renderer
(debug/structured_generation/validator.py).

Keeps four checks strictly independent:
  1. JSON & schema validity (`json_valid`)
  2. Evidence-ID membership & integrity (`evidence_ids_valid`)
  3. Programmatic citation rendering (`citation_rendering_valid`)
  4. Semantic evidence support (`semantic_support_status` = unverified until human review)
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from debug.structured_generation.schema import (
    EvidenceSufficiencyAssessment,
    EvidenceSufficiencyAssessmentV2_1,
    EvidenceSufficiencyAssessmentV2_2,
    StructuredAnswer,
    sanitize_evidence_text,
)

EMBEDDED_EID_RE = re.compile(r"\[E\d+\]", re.IGNORECASE)
INVENTED_CITE_RE = re.compile(
    r"(?:\[\d+\]|\(\s*E\d+\s*\)|\[(?:Ref|Source|Cite)\s*\d+\])",
    re.IGNORECASE,
)


def _strip_optional_json_fence(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def parse_and_validate_structured_output(
    raw_output: str | None,
    evidence_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Validate raw JSON output against StructuredAnswer, enforce evidence-ID
    membership, reject embedded citation strings in `statement`, and render
    `[E#]` markers programmatically from validated evidence IDs.
    """
    base_res: dict[str, Any] = {
        "json_valid": False,
        "evidence_ids_valid": False,
        "citation_rendering_valid": False,
        "semantic_support_status": "unverified_requires_human_review",
        "abstained": False,
        "abstention_reason": None,
        "rejection_reason": None,
        "parsed_claims": [],
        "rendered_answer": INSUFFICIENT_EVIDENCE_RESPONSE,
        "citations": [],
        "n_claims": 0,
        "claims_without_evidence": 0,
    }

    if raw_output is None or not raw_output.strip():
        base_res["rejection_reason"] = "empty_output"
        return base_res

    cleaned = _strip_optional_json_fence(raw_output)
    try:
        raw_obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        base_res["rejection_reason"] = f"malformed_json: {exc.msg}"
        return base_res

    try:
        parsed = StructuredAnswer.model_validate(raw_obj)
    except ValidationError as exc:
        base_res["rejection_reason"] = f"schema_validation_error: {exc.error_count()} error(s)"
        return base_res

    # Abstention invariants
    if parsed.abstain:
        if parsed.claims:
            base_res["rejection_reason"] = "abstention_with_non_empty_claims"
            return base_res
        base_res.update({
            "json_valid": True,
            "evidence_ids_valid": True,
            "citation_rendering_valid": True,
            "abstained": True,
            "abstention_reason": parsed.abstention_reason,
            "rendered_answer": INSUFFICIENT_EVIDENCE_RESPONSE,
            "citations": [],
            "n_claims": 0,
        })
        return base_res

    if not parsed.claims:
        base_res["rejection_reason"] = "non_abstention_with_empty_claims"
        return base_res

    base_res["json_valid"] = True

    # Application-side evidence-ID validation (never trust embedded strings in statement)
    claims_without_ev = 0
    errors: list[str] = []
    validated_claims: list[dict[str, Any]] = []
    used_eids_order: list[str] = []

    for c in parsed.claims:
        stmt = c.statement.strip()
        if EMBEDDED_EID_RE.search(stmt):
            errors.append(f"{c.claim_id}: embedded [E#] marker in statement")
        if INVENTED_CITE_RE.search(stmt):
            errors.append(f"{c.claim_id}: invented citation string in statement")

        if not c.evidence_ids:
            claims_without_ev += 1
            errors.append(f"{c.claim_id}: empty evidence_ids")
            continue

        seen_in_claim: set[str] = set()
        for eid in c.evidence_ids:
            if eid in seen_in_claim:
                errors.append(f"{c.claim_id}: duplicate evidence_id {eid}")
            seen_in_claim.add(eid)
            if eid not in evidence_map:
                errors.append(f"{c.claim_id}: unknown evidence_id {eid}")
            elif eid not in used_eids_order:
                used_eids_order.append(eid)

        validated_claims.append({
            "claim_id": c.claim_id,
            "statement": stmt,
            "evidence_ids": list(c.evidence_ids),
            "confidence": c.confidence,
        })

    base_res["n_claims"] = len(parsed.claims)
    base_res["claims_without_evidence"] = claims_without_ev

    if errors:
        base_res["rejection_reason"] = "; ".join(errors)
        base_res["parsed_claims"] = validated_claims
        return base_res

    base_res["evidence_ids_valid"] = True

    # Programmatic citation rendering from validated evidence IDs
    rendered_parts: list[str] = []
    for vc in validated_claims:
        markers = " ".join(f"[{eid}]" for eid in vc["evidence_ids"])
        stmt = vc["statement"]
        if stmt.endswith((".", "!", "?")):
            rendered_parts.append(f"{stmt[:-1]} {markers}{stmt[-1]}")
        else:
            rendered_parts.append(f"{stmt} {markers}.")

    citations = [
        {
            "evidence_id": eid,
            "chunk_id": evidence_map[eid]["chunk_id"],
            "paper_id": evidence_map[eid]["paper_id"],
            "page": evidence_map[eid]["page"],
            "section": evidence_map[eid]["section"],
            "evidence_type": evidence_map[eid]["evidence_type"],
        }
        for eid in used_eids_order
    ]

    base_res.update({
        "citation_rendering_valid": True,
        "parsed_claims": validated_claims,
        "rendered_answer": " ".join(rendered_parts),
        "citations": citations,
    })
    return base_res


def validate_sufficiency_assessment(
    raw_output: str | None,
    evidence_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Application-side validation for Stage A evidence sufficiency.
    Fails closed unless:
      1. JSON parses and validates against EvidenceSufficiencyAssessment.
      2. `sufficient` is True, `required_facts` is non-empty, `missing_facts` is empty.
      3. Every `supported_facts` entry references a valid EID in `evidence_map`
         and its `quote` is an exact substring of that passage after NUL sanitization.
      4. `len(supported_facts) >= len(required_facts)`.

    Note: Exact quotation matching proves text presence only, NOT semantic entailment.
    """
    res: dict[str, Any] = {
        "sufficiency_json_valid": False,
        "sufficiency_passed": False,
        "model_sufficient": False,
        "exact_quote_validation_rate": 0.0,
        "n_required_facts": 0,
        "n_supported_facts": 0,
        "n_quotes_verified": 0,
        "n_missing_facts": 0,
        "approved_evidence_ids": [],
        "rejection_reason": None,
        "parsed_assessment": None,
        "semantic_support_status": "unverified_exact_quote_only",
    }

    if raw_output is None or not raw_output.strip():
        res["rejection_reason"] = "empty_sufficiency_output"
        return res

    cleaned = _strip_optional_json_fence(raw_output)
    try:
        raw_obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        res["rejection_reason"] = f"malformed_sufficiency_json: {exc.msg}"
        return res

    try:
        parsed = EvidenceSufficiencyAssessment.model_validate(raw_obj)
    except ValidationError as exc:
        res["rejection_reason"] = f"sufficiency_schema_error: {exc.error_count()} error(s)"
        return res

    res["sufficiency_json_valid"] = True
    res["model_sufficient"] = parsed.sufficient
    res["n_required_facts"] = len(parsed.required_facts)
    res["n_supported_facts"] = len(parsed.supported_facts)
    res["n_missing_facts"] = len(parsed.missing_facts)
    res["parsed_assessment"] = parsed.model_dump()

    if not parsed.sufficient:
        res["rejection_reason"] = f"model_reported_insufficient: {parsed.reason or 'missing_facts'}"
        return res

    if not parsed.required_facts:
        res["rejection_reason"] = "no_required_facts_specified"
        return res

    if parsed.missing_facts:
        res["rejection_reason"] = f"missing_facts_non_empty: {parsed.missing_facts}"
        return res

    errors: list[str] = []
    verified_quotes = 0
    approved_eids: list[str] = []

    for idx, sf in enumerate(parsed.supported_facts, start=1):
        eid = sf.evidence_id.strip()
        if eid not in evidence_map:
            errors.append(f"fact_{idx}: unknown evidence_id {eid}")
            continue
        passage_text = sanitize_evidence_text(evidence_map[eid].get("evidence_text", ""))
        quote = sanitize_evidence_text(sf.quote)
        if not quote or quote not in passage_text:
            errors.append(f"fact_{idx}: quote not exact substring of {eid}")
            continue
        verified_quotes += 1
        if eid not in approved_eids:
            approved_eids.append(eid)

    res["n_quotes_verified"] = verified_quotes
    res["exact_quote_validation_rate"] = (
        round(verified_quotes / len(parsed.supported_facts), 4)
        if parsed.supported_facts
        else 0.0
    )

    if errors:
        res["rejection_reason"] = "; ".join(errors)
        return res

    if len(parsed.supported_facts) < len(parsed.required_facts):
        res["rejection_reason"] = (
            f"insufficient_supported_facts: {len(parsed.supported_facts)} < {len(parsed.required_facts)}"
        )
        return res

    res["sufficiency_passed"] = True
    res["approved_evidence_ids"] = approved_eids
    return res


def validate_sufficiency_assessment_v2_1(
    raw_output: str | None,
    evidence_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Phase 2.1 application-derived sufficiency validator (no model `sufficient` boolean).
    Independently verifies:
      1. JSON & schema validity (`EvidenceSufficiencyAssessmentV2_1`).
      2. Non-empty `required_facts` with unique `fact_id`s and no duplicate descriptions.
      3. Every `supported_facts` item references a known `fact_id` and valid `evidence_id`.
      4. Every `quote` is an exact substring of its sanitized passage.
      5. No duplicate `(fact_id, evidence_id, quote)` entries.
      6. Every `missing_fact_id` references a real `fact_id` in `required_facts`.
      7. `missing_fact_ids` is empty AND every `required_fact` `fact_id` is covered
         by at least one validated quotation (two quotes for F1 do not cover F2).
    """
    res: dict[str, Any] = {
        "sufficiency_json_valid": False,
        "sufficiency_passed": False,
        "exact_quote_validation_rate": 0.0,
        "n_required_facts": 0,
        "n_supported_facts": 0,
        "n_quotes_verified": 0,
        "n_missing_fact_ids": 0,
        "covered_fact_ids": [],
        "uncovered_fact_ids": [],
        "approved_evidence_ids": [],
        "rejection_reason": None,
        "parsed_assessment": None,
        "semantic_support_status": "unverified_exact_quote_only",
    }

    if raw_output is None or not raw_output.strip():
        res["rejection_reason"] = "empty_sufficiency_output"
        return res

    cleaned = _strip_optional_json_fence(raw_output)
    try:
        raw_obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        res["rejection_reason"] = f"malformed_sufficiency_json: {exc.msg}"
        return res

    try:
        parsed = EvidenceSufficiencyAssessmentV2_1.model_validate(raw_obj)
    except ValidationError as exc:
        res["rejection_reason"] = f"sufficiency_schema_error: {exc.error_count()} error(s)"
        return res

    res["sufficiency_json_valid"] = True
    res["n_required_facts"] = len(parsed.required_facts)
    res["n_supported_facts"] = len(parsed.supported_facts)
    res["n_missing_fact_ids"] = len(parsed.missing_fact_ids)
    res["parsed_assessment"] = parsed.model_dump()

    if not parsed.required_facts:
        res["rejection_reason"] = "no_required_facts_specified"
        return res

    req_ids: list[str] = []
    req_id_set: set[str] = set()
    seen_descs: set[str] = set()
    for rf in parsed.required_facts:
        fid = rf.fact_id.strip()
        desc_norm = rf.description.strip().lower()
        if fid in req_id_set:
            res["rejection_reason"] = f"duplicate_required_fact_id: {fid}"
            return res
        if desc_norm in seen_descs:
            res["rejection_reason"] = f"duplicate_required_fact_description: {rf.description}"
            return res
        req_id_set.add(fid)
        req_ids.append(fid)
        seen_descs.add(desc_norm)

    for mfid in parsed.missing_fact_ids:
        if mfid.strip() not in req_id_set:
            res["rejection_reason"] = f"unknown_missing_fact_id: {mfid}"
            return res

    errors: list[str] = []
    verified_quotes = 0
    covered_fact_ids: set[str] = set()
    approved_eids: list[str] = []
    seen_support_tuples: set[tuple[str, str, str]] = set()

    for idx, sf in enumerate(parsed.supported_facts, start=1):
        fid = sf.fact_id.strip()
        eid = sf.evidence_id.strip()
        quote = sanitize_evidence_text(sf.quote)

        if fid not in req_id_set:
            errors.append(f"support_{idx}: unknown fact_id {fid}")
            continue
        tup = (fid, eid, quote)
        if tup in seen_support_tuples:
            errors.append(f"support_{idx}: duplicate supporting entry for {fid}/{eid}")
            continue
        seen_support_tuples.add(tup)

        if eid not in evidence_map:
            errors.append(f"support_{idx}: unknown evidence_id {eid}")
            continue

        passage_text = sanitize_evidence_text(evidence_map[eid].get("evidence_text", ""))
        if not quote or quote not in passage_text:
            errors.append(f"support_{idx}: quote not exact substring of {eid}")
            continue

        verified_quotes += 1
        covered_fact_ids.add(fid)
        if eid not in approved_eids:
            approved_eids.append(eid)

    uncovered = [fid for fid in req_ids if fid not in covered_fact_ids]
    res["n_quotes_verified"] = verified_quotes
    res["exact_quote_validation_rate"] = (
        round(verified_quotes / len(parsed.supported_facts), 4)
        if parsed.supported_facts
        else 0.0
    )
    res["covered_fact_ids"] = [fid for fid in req_ids if fid in covered_fact_ids]
    res["uncovered_fact_ids"] = uncovered

    if errors:
        res["rejection_reason"] = "; ".join(errors)
        return res

    if parsed.missing_fact_ids:
        res["rejection_reason"] = f"missing_fact_ids_non_empty: {parsed.missing_fact_ids}"
        return res

    if uncovered:
        res["rejection_reason"] = f"uncovered_required_fact_ids: {uncovered}"
        return res

    res["sufficiency_passed"] = True
    res["approved_evidence_ids"] = approved_eids
    return res


def validate_sufficiency_assessment_v2_2(
    raw_output: str | None,
    evidence_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Phase 2.2 deterministic fact-coverage validator.
    Model provides only `required_facts`, `supported_facts`, and `reason`.
    Application derives `derived_missing_fact_ids` via set difference and passes
    Stage A only when every required fact has >=1 validated verbatim quotation.
    """
    res: dict[str, Any] = {
        "sufficiency_json_valid": False,
        "sufficiency_passed": False,
        "exact_quote_validation_rate": 0.0,
        "n_required_facts": 0,
        "n_supported_facts": 0,
        "n_quotes_verified": 0,
        "covered_fact_ids": [],
        "derived_missing_fact_ids": [],
        "approved_evidence_ids": [],
        "rejection_reason": None,
        "parsed_assessment": None,
        "semantic_support_status": "unverified_exact_quote_only",
    }

    if raw_output is None or not raw_output.strip():
        res["rejection_reason"] = "empty_sufficiency_output"
        return res

    cleaned = _strip_optional_json_fence(raw_output)
    try:
        raw_obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        res["rejection_reason"] = f"malformed_sufficiency_json: {exc.msg}"
        return res

    try:
        parsed = EvidenceSufficiencyAssessmentV2_2.model_validate(raw_obj)
    except ValidationError as exc:
        res["rejection_reason"] = f"sufficiency_schema_error: {exc.error_count()} error(s)"
        return res

    res["sufficiency_json_valid"] = True
    res["n_required_facts"] = len(parsed.required_facts)
    res["n_supported_facts"] = len(parsed.supported_facts)
    res["parsed_assessment"] = parsed.model_dump()

    if not parsed.required_facts:
        res["rejection_reason"] = "no_required_facts_specified"
        return res

    req_ids: list[str] = []
    req_id_set: set[str] = set()
    seen_descs: set[str] = set()
    for rf in parsed.required_facts:
        fid = rf.fact_id.strip()
        desc_norm = rf.description.strip().lower()
        if fid in req_id_set:
            res["rejection_reason"] = f"duplicate_required_fact_id: {fid}"
            return res
        if desc_norm in seen_descs:
            res["rejection_reason"] = f"duplicate_required_fact_description: {rf.description}"
            return res
        req_id_set.add(fid)
        req_ids.append(fid)
        seen_descs.add(desc_norm)

    errors: list[str] = []
    verified_quotes = 0
    covered_fact_ids: set[str] = set()
    approved_eids: list[str] = []
    seen_support_tuples: set[tuple[str, str, str]] = set()

    for idx, sf in enumerate(parsed.supported_facts, start=1):
        fid = sf.fact_id.strip()
        eid = sf.evidence_id.strip()
        quote = sanitize_evidence_text(sf.quote)

        if fid not in req_id_set:
            errors.append(f"support_{idx}: unknown fact_id {fid}")
            continue
        tup = (fid, eid, quote)
        if tup in seen_support_tuples:
            errors.append(f"support_{idx}: duplicate supporting entry for {fid}/{eid}")
            continue
        seen_support_tuples.add(tup)

        if eid not in evidence_map:
            errors.append(f"support_{idx}: unknown evidence_id {eid}")
            continue

        passage_text = sanitize_evidence_text(evidence_map[eid].get("evidence_text", ""))
        if not quote or quote not in passage_text:
            errors.append(f"support_{idx}: quote not exact substring of {eid}")
            continue

        verified_quotes += 1
        covered_fact_ids.add(fid)
        if eid not in approved_eids:
            approved_eids.append(eid)

    derived_missing = [fid for fid in req_ids if fid not in covered_fact_ids]
    res["n_quotes_verified"] = verified_quotes
    res["exact_quote_validation_rate"] = (
        round(verified_quotes / len(parsed.supported_facts), 4)
        if parsed.supported_facts
        else 0.0
    )
    res["covered_fact_ids"] = [fid for fid in req_ids if fid in covered_fact_ids]
    res["derived_missing_fact_ids"] = derived_missing

    if errors:
        res["rejection_reason"] = "; ".join(errors)
        return res

    if derived_missing:
        res["rejection_reason"] = f"derived_missing_fact_ids: {derived_missing}"
        return res

    res["sufficiency_passed"] = True
    res["approved_evidence_ids"] = approved_eids
    return res
