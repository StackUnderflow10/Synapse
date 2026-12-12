"""
Hardened Table-Aware & Equation-Aware Numerical Verifier V2
(debug/numerical_relationship_verifier_v2.py).

Isolated experimental module. Improvements over V1:
  - Never marks a claim `relationship_validated` when row OR column is unspecified.
  - Detects ambiguous table structure (merged/empty/duplicate headers, misaligned rows).
  - Enforces `requires_visual_review` on flagged tables and equations.
  - Separates literal/normalized equation matching, symbol-level comparison, and
    human semantic mathematical correctness (`pending_human_review`).
"""
from __future__ import annotations

import re
from typing import Any

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from debug.numerical_relationship_verifier import (
    _extract_numbers_excluding_doc_refs,
    _header_tokens,
    _norm_num,
    parse_table_from_evidence_text,
)
from debug.qa_citation_verifier import EVIDENCE_REF_RE, NUMBER_TOKEN_RE, split_claims

ALLOWED_NUMERICAL_STATUSES = (
    "relationship_validated",
    "numerical_relationship_mismatch",
    "number_found_relationship_unverified",
    "ambiguous_table_structure",
    "number_not_found_in_cited_evidence",
    "requires_visual_review",
)


def _check_table_structure_integrity(
    headers: list[str],
    rows: list[list[str]],
) -> tuple[bool, str | None]:
    """Detect merged/empty/duplicate headers or misaligned row lengths."""
    if not headers or not rows:
        return False, "Empty table headers or rows."
    if any(not h.strip() for h in headers[1:]):
        return False, "Table has empty/merged column headers."
    norm_headers = [h.strip().lower() for h in headers if h.strip()]
    if len(norm_headers) != len(set(norm_headers)):
        return False, "Table has duplicate/multi-level column headers."
    for idx, row in enumerate(rows):
        if len(row) != len(headers):
            return False, f"Row {idx} cell count ({len(row)}) != header count ({len(headers)})."
    return True, None


def verify_number_against_table_v2(
    num: str,
    claim_lower: str,
    table_headers: list[str],
    table_rows: list[list[str]],
    requires_visual_review: bool = False,
) -> dict[str, Any]:
    """
    Strictly verify a claimed number against a cited table:
    Both row entity AND column header must be explicitly identified in the claim
    and match the cell containing `num`.
    """
    if requires_visual_review:
        return {
            "found_in_table": None,
            "status": "requires_visual_review",
            "matched_cells": [],
            "reason": "Cited table is flagged requires_visual_review.",
        }

    struct_ok, struct_reason = _check_table_structure_integrity(table_headers, table_rows)
    if not struct_ok:
        return {
            "found_in_table": None,
            "status": "ambiguous_table_structure",
            "matched_cells": [],
            "reason": struct_reason,
        }

    norm_target = _norm_num(num)
    matches: list[tuple[str, str, str]] = []
    for row in table_rows:
        row_label = row[0].strip()
        for col_idx, cell in enumerate(row):
            col_header = table_headers[col_idx].strip()
            cell_nums = {_norm_num(n) for n in NUMBER_TOKEN_RE.findall(str(cell))}
            if norm_target in cell_nums or norm_target == _norm_num(str(cell)):
                matches.append((row_label, col_header, str(cell).strip()))

    if not matches:
        return {
            "found_in_table": False,
            "status": "number_not_found_in_cited_evidence",
            "matched_cells": [],
            "reason": f"Number {num} not found in cited table.",
        }

    claim_toks = set(re.findall(r"[a-z0-9]+", claim_lower))
    mentioned_headers = [
        h.strip() for h in table_headers[1:]
        if h.strip() and (_header_tokens(h) & claim_toks)
    ]
    mentioned_rows = [
        r[0].strip() for r in table_rows
        if r and r[0].strip() and re.search(rf"\b{re.escape(r[0].strip().lower())}\b", claim_lower)
    ]

    # Do NOT treat unspecified row or column references as automatically valid!
    if not mentioned_rows or not mentioned_headers:
        return {
            "found_in_table": True,
            "status": "number_found_relationship_unverified",
            "matched_cells": [
                {"row_label": rl, "column_header": ch, "cell_value": cv}
                for rl, ch, cv in matches
            ],
            "reason": (
                f"Cannot validate relationship for {num}: "
                f"mentioned_rows={mentioned_rows}, mentioned_headers={mentioned_headers}."
            ),
        }

    exact_pair_matches = [
        (rl, ch, cv) for rl, ch, cv in matches
        if rl in mentioned_rows and ch in mentioned_headers
    ]
    if len(exact_pair_matches) == 1:
        rl, ch, cv = exact_pair_matches[0]
        return {
            "found_in_table": True,
            "status": "relationship_validated",
            "matched_cells": [{"row_label": rl, "column_header": ch, "cell_value": cv}],
            "reason": None,
        }
    if len(exact_pair_matches) > 1:
        return {
            "found_in_table": True,
            "status": "number_found_relationship_unverified",
            "matched_cells": [
                {"row_label": rl, "column_header": ch, "cell_value": cv}
                for rl, ch, cv in exact_pair_matches
            ],
            "reason": f"Multiple matching (row, column) pairs for {num} in claim.",
        }

    m0 = matches[0]
    return {
        "found_in_table": True,
        "status": "numerical_relationship_mismatch",
        "matched_cells": [
            {"row_label": rl, "column_header": ch, "cell_value": cv}
            for rl, ch, cv in matches
        ],
        "reason": (
            f"Value {num} is at row='{m0[0]}', column='{m0[1]}', "
            f"but claim specifies rows={mentioned_rows}, columns={mentioned_headers}."
        ),
    }


def verify_equation_claim_v2(
    claim: str,
    eq_meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Separate literal/normalized formula matching, symbol-level comparison, and
    human semantic mathematical correctness (never auto-confirmed).
    """
    raw_eq = (eq_meta.get("latex") or eq_meta.get("raw_text") or eq_meta.get("evidence_text") or "").strip()
    req_rev = bool(eq_meta.get("requires_visual_review"))
    norm_eq = re.sub(r"\s+", "", raw_eq)
    norm_claim = re.sub(r"\s+", "", claim)

    eq_syms = set(re.findall(r"[A-Za-z_]+|\\[A-Za-z]+|[=+\-*/^]", raw_eq))
    claim_syms = set(re.findall(r"[A-Za-z_]+|\\[A-Za-z]+|[=+\-*/^]", claim))
    sym_overlap = round(len(eq_syms & claim_syms) / len(eq_syms), 4) if eq_syms else 0.0

    return {
        "equation_number": eq_meta.get("equation_number"),
        "requires_visual_review": req_rev,
        "status": "requires_visual_review" if req_rev else "structurally_inspected_not_semantically_verified",
        "literal_formula_match": bool(raw_eq and raw_eq in claim),
        "normalized_formula_match": bool(norm_eq and norm_eq in norm_claim),
        "symbol_level_overlap_proxy": sym_overlap,
        "semantic_mathematical_correctness": "pending_human_review",
    }


def verify_numerical_and_structured_v2(
    answer_text: str | None,
    evidence_map: dict[str, dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run hardened table/equation numerical relationship audit across all claims."""
    if not answer_text or answer_text.strip() == INSUFFICIENT_EVIDENCE_RESPONSE:
        return {
            "status": "not_applicable_abstention",
            "claims": [],
            "status_counts": {},
        }

    claims = split_claims(answer_text)
    claim_records: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {s: 0 for s in ALLOWED_NUMERICAL_STATUSES}

    for idx, claim in enumerate(claims, start=1):
        refs = list(dict.fromkeys(f"E{m}" for m in EVIDENCE_REF_RE.findall(claim)))
        valid_eids = [eid for eid in refs if eid in evidence_map]
        nums = _extract_numbers_excluding_doc_refs(claim)

        cited_tables: list[dict[str, Any]] = []
        cited_equations: list[dict[str, Any]] = []
        combined_ev_texts: list[str] = []

        for eid in valid_eids:
            ev = evidence_map[eid]
            ev_text = ev.get("evidence_text", "")
            combined_ev_texts.append(ev_text)
            c_meta = chunk_lookup.get(ev["chunk_id"], {}) if chunk_lookup else {}

            if c_meta.get("type") == "table" or "Columns:" in ev_text:
                headers = c_meta.get("headers")
                rows = c_meta.get("rows")
                if not (headers and rows):
                    parsed = parse_table_from_evidence_text(ev_text)
                    if parsed:
                        headers, rows = parsed["headers"], parsed["rows"]
                cited_tables.append({
                    "eid": eid,
                    "headers": headers or [],
                    "rows": rows or [],
                    "requires_visual_review": bool(c_meta.get("requires_visual_review")),
                })

            if c_meta.get("type") == "equation":
                cited_equations.append(verify_equation_claim_v2(claim, {**ev, **c_meta}))

        combined_ev = "\n".join(combined_ev_texts)
        ev_norm_nums = {_norm_num(n) for n in NUMBER_TOKEN_RE.findall(combined_ev)}
        claim_lower = claim.lower()

        num_checks: list[dict[str, Any]] = []
        for num in nums:
            if not valid_eids:
                res = {
                    "number": num,
                    "found_in_table": False,
                    "status": "number_not_found_in_cited_evidence",
                    "matched_cells": [],
                    "reason": "No valid cited evidence.",
                }
            elif cited_tables:
                tbl_res = [
                    verify_number_against_table_v2(
                        num, claim_lower, t["headers"], t["rows"], t["requires_visual_review"]
                    )
                    for t in cited_tables
                ]
                # Priority order: validated > mismatch > requires_visual_review > ambiguous > unverified > not_found
                priority = (
                    "relationship_validated",
                    "numerical_relationship_mismatch",
                    "requires_visual_review",
                    "ambiguous_table_structure",
                    "number_found_relationship_unverified",
                    "number_not_found_in_cited_evidence",
                )
                chosen = None
                for st in priority:
                    chosen = next((r for r in tbl_res if r["status"] == st), None)
                    if chosen is not None:
                        break
                res = {"number": num, **(chosen or tbl_res[0])}
            else:
                if _norm_num(num) in ev_norm_nums:
                    res = {
                        "number": num,
                        "found_in_table": None,
                        "status": "number_found_relationship_unverified",
                        "matched_cells": [],
                        "reason": "Number found in prose without structured table verification.",
                    }
                else:
                    res = {
                        "number": num,
                        "found_in_table": False,
                        "status": "number_not_found_in_cited_evidence",
                        "matched_cells": [],
                        "reason": f"Number {num} not found in cited evidence.",
                    }

            status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1
            num_checks.append(res)

        claim_records.append({
            "claim_index": idx,
            "claim_text": claim,
            "cited_eids": refs,
            "equation_checks": cited_equations,
            "numerical_checks": num_checks,
            "semantic_support_human_review": "pending_human_review",
        })

    return {
        "status": "audited",
        "claims": claim_records,
        "status_counts": status_counts,
    }
