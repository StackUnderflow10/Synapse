"""
Canonical Source-Level Gold Evidence Mapping & Comparable Retrieval Evaluation
(debug/canonical_gold_evaluation.py).

Establishes a common source-level canonical mapping for every frozen gold span
across V2 prose and V3.1 structured representations, without altering frozen
annotations or V1/V2 production code.

Separates:
  - Source-level retrieval coverage (any valid source representation retrieved)
  - Generation-eligible evidence coverage (passes `_check_review_eligibility()`)
  - Best-case / worst-case sensitivity bounds for ambiguous mappings.
"""
from __future__ import annotations

from typing import Any

from debug.run_paper_scoped_gate1_v2 import map_gold_span_to_v2_chunks
from debug.run_paper_scoped_v3_1_ablation import map_gold_span_strict, map_v3_1_gold_span
from debug.v3_retrieval_safeguards import _check_review_eligibility


def build_canonical_gold_mappings(
    papers_data: list[dict[str, Any]],
    ext_blocks_by_paper: dict[str, list[dict[str, Any]]],
    v2_chunks_by_paper: dict[str, list[dict[str, Any]]],
    v3_chunks_by_paper: dict[str, list[dict[str, Any]]],
    v3_1_chunks_by_paper: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """
    Build one canonical mapping record per frozen gold span (134 total across 50 answerable Qs),
    recording both V2 prose representations and V3.1 prose/structured representations.
    """
    records: list[dict[str, Any]] = []
    for pdata in papers_data:
        pid = pdata["paper_id"]
        ext_blocks = ext_blocks_by_paper[pid]
        v2_chunks = v2_chunks_by_paper[pid]
        v3_chunks = v3_chunks_by_paper[pid]
        v3_1_chunks = v3_1_chunks_by_paper[pid]

        v3_1_by_v2 = {
            c["v2_chunk_id"]: c["chunk_id"]
            for c in v3_1_chunks
            if c.get("layer") == "prose" and c.get("v2_chunk_id")
        }
        v3_1_struct_by_id = {
            c["chunk_id"]: c
            for c in v3_1_chunks
            if c.get("layer") == "structured"
        }

        for q in pdata["questions"]:
            if not q["answerable"]:
                continue
            qid = q["id"]
            for role in ("gold_direct", "gold_supporting"):
                for idx, span in enumerate(q.get(role, [])):
                    span_id = f"{qid}:{role}:{idx}"
                    v2_m = map_gold_span_to_v2_chunks(pid, span, ext_blocks, v2_chunks)
                    v3_m = map_gold_span_strict(
                        pid, span, ext_blocks, v3_chunks, question_text=q["question"]
                    )
                    v3_1_m = map_v3_1_gold_span(
                        pid, span, ext_blocks, v3_1_chunks, v3_m, v2_m
                    )

                    v2_cids = list(v2_m.get("matched_chunk_ids", []))
                    v3_1_prose_cids = [v3_1_by_v2[cid] for cid in v2_cids if cid in v3_1_by_v2]
                    v3_1_struct_cids = [
                        cid for cid in v3_1_m.get("matched_chunk_ids", [])
                        if cid in v3_1_struct_by_id
                    ]

                    # A canonical span is validly represented by its verified V2 prose chunks
                    # (when V2 matched via exact/normalized/boundary_overlap) AND/OR its
                    # V3.1 structured chunks (when V3.1 mapped to structured).
                    valid_source_cids = list(dict.fromkeys(v2_cids + v3_1_prose_cids + v3_1_struct_cids))

                    prov = v3_1_m.get("source_provenance", [])
                    req_visual_review = any(bool(p.get("requires_visual_review")) for p in prov)
                    ambiguous = bool(v2_m.get("ambiguous")) or bool(v3_1_m.get("ambiguous"))
                    requires_all = bool(v2_m.get("requires_all_chunks")) or bool(v3_1_m.get("requires_all_chunks"))

                    mm_v2 = v2_m.get("match_type", "unmapped")
                    mm_v3_1 = v3_1_m.get("mapping_method", "unmapped")
                    if mm_v2 == "exact" or "exact_text" in mm_v3_1:
                        conf = "high"
                    elif "exact_normalized" in mm_v2 or "table_number_grid_match" in mm_v3_1 or "table_exact_header_match" in mm_v3_1:
                        conf = "medium_high"
                    elif ambiguous or mm_v3_1.endswith(":unmapped"):
                        conf = "low_ambiguous"
                    else:
                        conf = "medium_heuristic"

                    records.append({
                        "span_id": span_id,
                        "question_id": qid,
                        "paper_id": pid,
                        "question_type": q["type"],
                        "gold_role": role,
                        "evidence_type": v3_1_m.get("evidence_type", "text"),
                        "quote": span["quote"],
                        "start": span["start"],
                        "end": span["end"],
                        "page": v3_1_m.get("page") or v2_m.get("page"),
                        "section": v3_1_m.get("section") or v2_m.get("section"),
                        "v2_chunk_ids": v2_cids,
                        "v3_1_prose_chunk_ids": v3_1_prose_cids,
                        "v3_1_structured_chunk_ids": v3_1_struct_cids,
                        "valid_source_chunk_ids": valid_source_cids,
                        "requires_all_chunks": requires_all,
                        "required_v2_chunk_ids": list(v2_m.get("required_chunk_ids", [])) if v2_m.get("requires_all_chunks") else [],
                        "required_v3_1_chunk_ids": list(v3_1_m.get("required_chunk_ids", [])) if v3_1_m.get("requires_all_chunks") else [],
                        "v2_mapping_method": mm_v2,
                        "v3_1_mapping_method": mm_v3_1,
                        "mapping_method": f"v2={mm_v2};v3_1={mm_v3_1}",
                        "mapping_confidence": conf,
                        "ambiguous": ambiguous,
                        "requires_visual_review": req_visual_review,
                    })
    return records


def _is_chunk_eligible(cid: str, chunk_lookup: dict[str, dict[str, Any]]) -> tuple[bool, str | None]:
    c = chunk_lookup.get(cid)
    if c is None:
        return False, "missing_chunk_metadata"
    if c.get("layer") in (None, "prose", "v2_prose"):
        # V2 prose layer is automated_prose_extraction -> eligible
        return True, None
    return _check_review_eligibility(c.get("requires_visual_review"), c.get("evidence_review_status"))


def evaluate_canonical_span_hit(
    canonical_span: dict[str, Any],
    retrieved_ids: set[str],
    chunk_lookup: dict[str, dict[str, Any]],
    eligible_only: bool,
    ambiguity_mode: str = "standard",
) -> tuple[bool, list[str]]:
    """
    Determine whether `canonical_span` is satisfied by `retrieved_ids`.

    ambiguity_mode:
      - "standard" / "best_case": any valid source representation in `retrieved_ids`
        (or all required chunks when `requires_all_chunks=True`).
      - "worst_case": ambiguous spans require ALL candidate chunks to be retrieved
        (conservative lower bound).
    """
    valid_v2 = set(canonical_span["v2_chunk_ids"])
    valid_prose = set(canonical_span["v3_1_prose_chunk_ids"])
    valid_struct = set(canonical_span["v3_1_structured_chunk_ids"])

    def _filter_elig(cids: set[str]) -> set[str]:
        if not eligible_only:
            return cids
        return {cid for cid in cids if _is_chunk_eligible(cid, chunk_lookup)[0]}

    elig_v2 = _filter_elig(valid_v2)
    elig_prose = _filter_elig(valid_prose)
    elig_struct = _filter_elig(valid_struct)

    matched_reps: list[str] = []

    if canonical_span.get("requires_all_chunks"):
        req_v2 = set(canonical_span.get("required_v2_chunk_ids") or valid_v2)
        if req_v2 and req_v2.issubset(retrieved_ids) and req_v2.issubset(elig_v2 if eligible_only else req_v2):
            matched_reps.extend(sorted(req_v2))
        req_v3_1 = set(canonical_span.get("required_v3_1_chunk_ids") or valid_struct)
        if req_v3_1 and req_v3_1.issubset(retrieved_ids) and req_v3_1.issubset((elig_prose | elig_struct) if eligible_only else req_v3_1):
            matched_reps.extend(sorted(req_v3_1))
        return bool(matched_reps), matched_reps

    if ambiguity_mode == "worst_case" and canonical_span.get("ambiguous"):
        # Conservative lower bound: ambiguous span counts only if ALL candidate representations
        # on the V2 or V3.1 side were retrieved and eligible.
        if valid_v2 and valid_v2.issubset(retrieved_ids & elig_v2):
            matched_reps.extend(sorted(valid_v2))
        if valid_struct and valid_struct.issubset(retrieved_ids & elig_struct):
            matched_reps.extend(sorted(valid_struct))
        return bool(matched_reps), matched_reps

    # Standard / best_case: any valid representation retrieved (V2 prose, V3.1 prose, or V3.1 structured)
    hit_v2 = sorted(retrieved_ids & elig_v2)
    hit_prose = sorted(retrieved_ids & elig_prose)
    hit_struct = sorted(retrieved_ids & elig_struct)
    matched_reps = list(dict.fromkeys(hit_v2 + hit_prose + hit_struct))
    return bool(matched_reps), matched_reps


def evaluate_canonical_retrieval_at_cutoffs(
    questions: list[dict[str, Any]],
    spans_by_qid: dict[str, list[dict[str, Any]]],
    rankings_by_qid: dict[str, list[dict[str, Any]]],
    chunk_lookup: dict[str, dict[str, Any]],
    cutoffs: tuple[int, ...] = (5, 8, 10),
    eligible_only: bool = False,
    ambiguity_mode: str = "standard",
) -> dict[str, Any]:
    """
    Evaluate comparable retrieval metrics at @5, @8, @10 using canonical gold spans.
    For `eligible_only=True`, ineligible chunks do NOT satisfy spans, while raw ranks
    are preserved (no rank promotion).
    """
    ans_qs = [q for q in questions if q["answerable"]]
    by_cutoff: dict[str, Any] = {}
    per_question: dict[str, Any] = {}

    for k in cutoffs:
        all_gold_hits: list[int] = []
        first_gold_hits: list[int] = []
        span_recalls: list[float] = []
        mrrs: list[float] = []

        for q in ans_qs:
            qid = q["id"]
            spans = spans_by_qid.get(qid, [])
            ranked = rankings_by_qid.get(qid, [])[:k]
            ret_ids = {r["chunk_id"] for r in ranked}

            span_hits = []
            for sp in spans:
                hit, _ = evaluate_canonical_span_hit(
                    sp, ret_ids, chunk_lookup, eligible_only=eligible_only, ambiguity_mode=ambiguity_mode
                )
                span_hits.append(1 if hit else 0)

            all_hit = int(all(span_hits)) if span_hits else 0
            first_hit = int(any(span_hits)) if span_hits else 0
            s_rec = (sum(span_hits) / len(span_hits)) if span_hits else 0.0

            # First-gold RR@k preserving raw rank positions
            rr = 0.0
            for r in ranked:
                cid_set = {r["chunk_id"]}
                if any(
                    evaluate_canonical_span_hit(
                        sp, cid_set, chunk_lookup, eligible_only=eligible_only, ambiguity_mode=ambiguity_mode
                    )[0]
                    for sp in spans
                ):
                    rr = 1.0 / float(r["rank"])
                    break

            all_gold_hits.append(all_hit)
            first_gold_hits.append(first_hit)
            span_recalls.append(s_rec)
            mrrs.append(rr)

            if k == 8:
                per_question[qid] = {
                    "all_gold_hit_at_8": all_hit,
                    "first_gold_hit_at_8": first_hit,
                    "span_recall_at_8": round(s_rec, 4),
                    "mrr_at_8": round(rr, 4),
                }

        n = len(ans_qs) or 1
        by_cutoff[str(k)] = {
            "n_answerable": len(ans_qs),
            "all_gold_recall": round(sum(all_gold_hits) / n, 4),
            "first_gold_recall": round(sum(first_gold_hits) / n, 4),
            "mean_span_recall": round(sum(span_recalls) / n, 4),
            "mrr": round(sum(mrrs) / n, 4),
            "all_gold_hit_vector": all_gold_hits,
        }

    return {
        "eligible_only": eligible_only,
        "ambiguity_mode": ambiguity_mode,
        "by_cutoff": by_cutoff,
        "per_question_at_8": per_question,
    }
