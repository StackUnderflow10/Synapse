"""
Table-Aware & Equation-Aware Numerical Relationship Verifier
(debug/numerical_relationship_verifier.py).

Distinguishes mere presence of a number in evidence from structural validation
of its relationship to the correct table row (entity/dataset/model) and column
(metric/attribute), and separates structural checks from human semantic review.
"""
from __future__ import annotations

import re
from typing import Any

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from debug.qa_citation_verifier import (
    DOC_REF_RE,
    EVIDENCE_REF_RE,
    NUMBER_TOKEN_RE,
    split_claims,
)


def _norm_num(val: str) -> str:
    """Normalize commas in numbers like 14,790 -> 14790 for matching."""
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", val.strip())


def _extract_numbers_excluding_doc_refs(text: str) -> list[str]:
    cleaned = DOC_REF_RE.sub(" ", EVIDENCE_REF_RE.sub(" ", text))
    return NUMBER_TOKEN_RE.findall(cleaned)


def parse_table_from_evidence_text(evidence_text: str) -> dict[str, Any] | None:
    """
    Parse structured Columns / Rows from V3/V3.1 table `evidence_text` when
    structured `headers`/`rows` metadata is not directly attached.
    """
    if "Columns:" not in evidence_text or "Rows:" not in evidence_text:
        return None
    lines = [ln.strip() for ln in evidence_text.splitlines()]
    headers: list[str] = []
    rows: list[list[str]] = []
    mode: str | None = None
    for ln in lines:
        if ln == "Columns:":
            mode = "cols"
            continue
        if ln == "Rows:":
            mode = "rows"
            continue
        if not ln:
            continue
        if mode == "cols" and not headers and "|" in ln:
            headers = [h.strip() for h in ln.split("|")]
            mode = None
        elif mode == "rows" and "|" in ln:
            rows.append([c.strip() for c in ln.split("|")])
    if not headers or not rows:
        return None
    return {"headers": headers, "rows": rows}


def _header_tokens(header: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", header.lower()) if len(t) >= 2}


def _verify_number_against_table(
    num: str,
    claim_lower: str,
    table_headers: list[str],
    table_rows: list[list[str]],
) -> dict[str, Any]:
    """
    Check if `num` appears in `table_rows`, and whether the claim's row/column
    references match that cell's row label and column header.
    """
    norm_target = _norm_num(num)
    matches: list[tuple[str, str, str]] = []  # (row_label, col_header, cell_val)

    for row in table_rows:
        row_label = row[0] if row else ""
        for col_idx, cell in enumerate(row):
            col_header = table_headers[col_idx] if col_idx < len(table_headers) else f"col_{col_idx}"
            cell_nums = {_norm_num(n) for n in NUMBER_TOKEN_RE.findall(str(cell))}
            if norm_target in cell_nums or norm_target == _norm_num(str(cell)):
                matches.append((row_label, col_header, str(cell)))

    if not matches:
        return {
            "found_in_table": False,
            "status": "number_not_found_in_cited_evidence",
            "matched_cells": [],
            "reason": f"Number {num} not found in cited table cells.",
        }

    # Which column headers from this table are explicitly mentioned in the claim?
    claim_toks = set(re.findall(r"[a-z0-9]+", claim_lower))
    mentioned_headers = [
        h for h in table_headers[1:]
        if h.strip() and (_header_tokens(h) & claim_toks)
    ]

    # Which row labels from this table are explicitly mentioned in the claim?
    mentioned_rows = [
        r[0] for r in table_rows
        if r and r[0].strip() and r[0].strip().lower() in claim_lower
    ]

    for row_label, col_header, cell_val in matches:
        row_ok = (not mentioned_rows) or (row_label in mentioned_rows)
        col_ok = (not mentioned_headers) or (col_header in mentioned_headers)
        if row_ok and col_ok:
            return {
                "found_in_table": True,
                "status": "relationship_validated",
                "matched_cells": [
                    {"row_label": row_label, "column_header": col_header, "cell_value": cell_val}
                ],
                "reason": None,
            }

    # Mismatch: number exists in table, but claim pairs it with a different row or column!
    m0 = matches[0]
    return {
        "found_in_table": True,
        "status": "numerical_relationship_mismatch",
        "matched_cells": [
            {"row_label": rl, "column_header": ch, "cell_value": cv}
            for rl, ch, cv in matches
        ],
        "reason": (
            f"Value {num} belongs to row='{m0[0]}', column='{m0[1]}', "
            f"but claim mentions rows={mentioned_rows or ['unspecified']}, "
            f"columns={mentioned_headers or ['unspecified']}."
        ),
    }


def verify_numerical_and_structured_relationships(
    answer_text: str | None,
    evidence_map: dict[str, dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Audit every claim's numerical & structured (table/equation) relationships
    against the evidence passages it cites.
    """
    if not answer_text or answer_text.strip() == INSUFFICIENT_EVIDENCE_RESPONSE:
        return {
            "status": "not_applicable_abstention",
            "claims": [],
            "n_claims": 0,
            "n_numbers_checked": 0,
            "n_relationship_validated": 0,
            "n_relationship_mismatches": 0,
            "n_numbers_not_found": 0,
            "n_prose_numbers_unstructured": 0,
            "n_equation_review_flagged": 0,
        }

    claims = split_claims(answer_text)
    claim_records: list[dict[str, Any]] = []
    n_checked = 0
    n_validated = 0
    n_mismatch = 0
    n_not_found = 0
    n_prose_unstructured = 0
    n_eq_flagged = 0

    for idx, claim in enumerate(claims, start=1):
        refs = list(dict.fromkeys(f"E{m}" for m in EVIDENCE_REF_RE.findall(claim)))
        valid_eids = [eid for eid in refs if eid in evidence_map]
        invalid_eids = [eid for eid in refs if eid not in evidence_map]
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
                if headers and rows:
                    cited_tables.append({
                        "eid": eid,
                        "table_number": c_meta.get("table_number"),
                        "headers": headers,
                        "rows": rows,
                        "page": ev.get("page"),
                        "evidence_review_status": c_meta.get("evidence_review_status", "verified"),
                    })

            if c_meta.get("type") == "equation":
                eq_info = {
                    "eid": eid,
                    "equation_number": c_meta.get("equation_number"),
                    "latex": c_meta.get("latex") or c_meta.get("raw_text"),
                    "page": ev.get("page"),
                    "requires_visual_review": bool(c_meta.get("requires_visual_review")),
                }
                if eq_info["requires_visual_review"]:
                    n_eq_flagged += 1
                cited_equations.append(eq_info)

        combined_ev = "\n".join(combined_ev_texts)
        ev_norm_nums = {_norm_num(n) for n in NUMBER_TOKEN_RE.findall(combined_ev)}

        num_checks: list[dict[str, Any]] = []
        claim_lower = claim.lower()
        for num in nums:
            n_checked += 1
            norm_n = _norm_num(num)
            if not valid_eids:
                n_not_found += 1
                num_checks.append({
                    "number": num,
                    "numerical_value_found": False,
                    "numerical_relationship_status": "number_not_found_in_cited_evidence",
                    "reason": "Claim has no valid cited evidence.",
                })
                continue

            if cited_tables:
                # Check against all cited tables; validated if any table validates it,
                # mismatch if found in table with wrong row/col!
                tbl_results = [
                    _verify_number_against_table(num, claim_lower, tbl["headers"], tbl["rows"])
                    for tbl in cited_tables
                ]
                validated = next((r for r in tbl_results if r["status"] == "relationship_validated"), None)
                mismatch = next((r for r in tbl_results if r["status"] == "numerical_relationship_mismatch"), None)
                if validated:
                    n_validated += 1
                    num_checks.append({
                        "number": num,
                        "numerical_value_found": True,
                        "numerical_relationship_status": "relationship_validated",
                        "matched_cells": validated["matched_cells"],
                        "reason": None,
                    })
                elif mismatch:
                    n_mismatch += 1
                    num_checks.append({
                        "number": num,
                        "numerical_value_found": True,
                        "numerical_relationship_status": "numerical_relationship_mismatch",
                        "matched_cells": mismatch["matched_cells"],
                        "reason": mismatch["reason"],
                    })
                elif norm_n in ev_norm_nums:
                    n_prose_unstructured += 1
                    num_checks.append({
                        "number": num,
                        "numerical_value_found": True,
                        "numerical_relationship_status": "number_found_prose_no_table_structure",
                        "reason": None,
                    })
                else:
                    n_not_found += 1
                    num_checks.append({
                        "number": num,
                        "numerical_value_found": False,
                        "numerical_relationship_status": "number_not_found_in_cited_evidence",
                        "reason": f"Number {num} not found in cited evidence.",
                    })
            else:
                if norm_n in ev_norm_nums:
                    n_prose_unstructured += 1
                    num_checks.append({
                        "number": num,
                        "numerical_value_found": True,
                        "numerical_relationship_status": "number_found_prose_no_table_structure",
                        "reason": None,
                    })
                else:
                    n_not_found += 1
                    num_checks.append({
                        "number": num,
                        "numerical_value_found": False,
                        "numerical_relationship_status": "number_not_found_in_cited_evidence",
                        "reason": f"Number {num} not found in cited evidence.",
                    })

        claim_records.append({
            "claim_index": idx,
            "claim_text": claim,
            "citation_syntax_valid": bool(refs),
            "evidence_id_exists": bool(valid_eids) and not invalid_eids,
            "claim_structurally_linked": bool(valid_eids) and not invalid_eids,
            "cited_eids": refs,
            "cited_tables_count": len(cited_tables),
            "cited_equations": cited_equations,
            "numerical_checks": num_checks,
            "semantic_support_human_review": "pending_human_review",
        })

    return {
        "status": "audited",
        "claims": claim_records,
        "n_claims": len(claims),
        "n_numbers_checked": n_checked,
        "n_relationship_validated": n_validated,
        "n_relationship_mismatches": n_mismatch,
        "n_numbers_not_found": n_not_found,
        "n_prose_numbers_unstructured": n_prose_unstructured,
        "n_equation_review_flagged": n_eq_flagged,
    }
