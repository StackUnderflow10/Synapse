"""
Experimental V3 Visual-Review Safeguards for Retrieval & QA (debug/v3_retrieval_safeguards.py).

Terminology:
  - `verified`: accepted by automated structural extraction checks (does NOT mean
    independently confirmed by a human).
  - `visually_verified`: explicitly confirmed by a human reviewer inspecting the
    original PDF region.
  - `requires_visual_review`: ambiguous or potentially incomplete extraction.

Enforcement:
  1. `V3BM25Index` indexes all chunks so flagged passages remain searchable and
     auditable for diagnostics and visual inspection.
  2. `prepare_v3_generation_context()` / `build_v3_evidence_context()` strictly
     separate retrieved candidates from generation-eligible evidence: only
     `verified` and `visually_verified` passages are assigned [E#] IDs and
     supplied to the LLM. Flagged `requires_visual_review` content is withheld
     from the generation prompt to prevent citation-substitution leakage.
  3. `run_v3_grounded_qa()` records full provenance (all retrieved candidates,
     supplied evidence, eligible IDs, withheld chunks, used IDs, and safeguard
     decision) and rejects unsupported or ungrounded answers.

Isolated to experimental V3; does not modify V1/V2 production paths or frozen benchmarks.
"""
from typing import Any

from app.generation.llm import LLMService, LLMServiceError
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT
from app.schemas.answer import Citation, QAResponse
from benchmark.retrieval.bm25 import BM25Retriever
from debug.qa_citation_verifier import EVIDENCE_REF_RE, verify_qa_response

_ELIGIBLE_REVIEW_STATUSES = frozenset({"verified", "visually_verified"})


class V3BM25Index:
    """
    Experimental V3 paper-scoped BM25 index preserving all chunks (including
    `requires_visual_review`) and propagating review/provenance metadata.
    """

    def __init__(self, chunks: list[dict]):
        self.chunks_by_id: dict[str, dict] = {c["chunk_id"]: c for c in chunks}
        self._bm25 = BM25Retriever(chunks)

    def retrieve(self, query: str, top_k: int = 8) -> list[dict]:
        ranked = self._bm25.rank(query)[:top_k]
        results: list[dict] = []
        for rank_idx, item in enumerate(ranked, start=1):
            chunk = self.chunks_by_id[item["chunk_id"]]
            results.append({
                **chunk,
                "rank": rank_idx,
                "score": item["score"],
            })
        return results


def _check_review_eligibility(raw_req_review: Any, raw_status: Any) -> tuple[bool, str | None]:
    """
    Fail-closed eligibility check. Only consistent:
      - (requires_visual_review=False, evidence_review_status='verified')
      - (requires_visual_review=False, evidence_review_status='visually_verified')
    are eligible for answer generation.
    """
    if raw_req_review is False and raw_status in _ELIGIBLE_REVIEW_STATUSES:
        return True, None
    if raw_req_review is True and raw_status in _ELIGIBLE_REVIEW_STATUSES:
        return False, f"contradictory_metadata:requires_visual_review=True_with_status={raw_status}"
    if raw_req_review is False and raw_status == "requires_visual_review":
        return False, "contradictory_metadata:requires_visual_review=False_with_status=requires_visual_review"
    if raw_req_review is True:
        return False, "requires_visual_review=True"
    if raw_status == "requires_visual_review":
        return False, "evidence_review_status=requires_visual_review"
    return (
        False,
        f"invalid_or_missing_review_metadata:requires_visual_review={raw_req_review!r},evidence_review_status={raw_status!r}",
    )


def _candidate_metadata(p: dict) -> dict[str, Any]:
    raw_req_review = p.get("requires_visual_review")
    raw_status = p.get("evidence_review_status")
    eligible, withheld_reason = _check_review_eligibility(raw_req_review, raw_status)
    return {
        "chunk_id": p["chunk_id"],
        "type": p.get("type", "text"),
        "paper_id": p["paper_id"],
        "section": p.get("section"),
        "subsection": p.get("subsection"),
        "page": p["page"],
        "requires_visual_review": raw_req_review,
        "evidence_review_status": raw_status,
        "generation_eligible": eligible,
        "withheld_reason": withheld_reason,
        "extraction_method": p.get("extraction_method"),
        "source_bbox": p.get("source_bbox"),
        "asset_path": p.get("asset_path"),
        "caption": p.get("caption"),
    }


def prepare_v3_generation_context(retrieved_passages: list[dict]) -> dict[str, Any]:
    """
    Separate retrieved candidate chunks from generation-eligible evidence.
    Only passages with consistent (`requires_visual_review=False` and
    `evidence_review_status` in `verified` | `visually_verified`) receive [E#] IDs
    and appear in `evidence_blocks_text`. Contradictory, unknown, or flagged
    passages are withheld while retaining original metadata and `withheld_reason`.
    """
    retrieved_candidates: list[dict[str, Any]] = []
    supplied_to_llm: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    eligible_evidence_map: dict[str, dict] = {}
    evidence_blocks: list[str] = []

    eligible_counter = 0
    for p in retrieved_passages:
        meta = _candidate_metadata(p)
        retrieved_candidates.append(meta)

        if not meta["generation_eligible"]:
            withheld.append(meta)
            continue

        rev_status = meta["evidence_review_status"]
        eligible_counter += 1
        eid = f"E{eligible_counter}"
        eligible_evidence_map[eid] = {
            **meta,
            "evidence_id": eid,
            "evidence_text": p["evidence_text"],
        }
        supplied_to_llm.append({**meta, "evidence_id": eid})
        sec_label = f"{p['section']} > {p['subsection']}" if p.get("subsection") else p["section"]
        evidence_blocks.append(
            f"\n[{eid}]\n"
            f"Paper ID: {p['paper_id']}\n"
            f"Section: {sec_label}\n"
            f"Page: {p['page']}\n"
            f"Element Type: {p.get('type', 'text')}\n"
            f"Evidence Status: {rev_status}\n\n"
            f"Evidence:\n{p['evidence_text']}\n"
        )

    return {
        "retrieved_candidates": retrieved_candidates,
        "supplied_to_llm_evidence": supplied_to_llm,
        "eligible_evidence_ids": list(eligible_evidence_map.keys()),
        "withheld_for_visual_review": withheld,
        "eligible_evidence_map": eligible_evidence_map,
        "evidence_blocks_text": "".join(evidence_blocks),
    }


def build_v3_evidence_context(retrieved_passages: list[dict]) -> tuple[dict[str, dict], str]:
    """Return `(eligible_evidence_map, eligible_evidence_blocks_text)` with flagged content withheld."""
    ctx = prepare_v3_generation_context(retrieved_passages)
    return ctx["eligible_evidence_map"], ctx["evidence_blocks_text"]


def apply_v3_visual_review_safeguard(
    qa_response: dict,
    evidence_map: dict[str, dict],
    canonical_texts_by_paper: dict[str, str] | None = None,
) -> dict:
    """
    Verify a structured QAResponse against `evidence_map`, blocking any cited
    `requires_visual_review` passage (defense-in-depth) as well as unsupported claims.
    """
    if qa_response.get("insufficient_evidence"):
        ver = verify_qa_response(
            qa_response, evidence_map, canonical_texts_by_paper=canonical_texts_by_paper
        )
        return {
            "post_safeguard_qa_response": qa_response,
            "visual_review_blocked": False,
            "blocked_evidence_ids": [],
            "blocked_metadata": [],
            "citation_verification": ver,
        }

    cited_eids: list[str] = []
    for c in qa_response.get("citations", []):
        eid = c.get("evidence_id")
        if eid and eid not in cited_eids:
            cited_eids.append(eid)
    for m in EVIDENCE_REF_RE.findall(qa_response.get("answer", "")):
        eid = f"E{m}"
        if eid not in cited_eids:
            cited_eids.append(eid)

    blocked_eids: list[str] = []
    blocked_meta: list[dict[str, Any]] = []
    for eid in cited_eids:
        ev = evidence_map.get(eid)
        if ev is None:
            continue
        eligible, _ = _check_review_eligibility(
            ev.get("requires_visual_review"), ev.get("evidence_review_status")
        )
        if not eligible:
            blocked_eids.append(eid)
            blocked_meta.append(_candidate_metadata(ev))

    if blocked_eids:
        blocked_resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=[
                f"Visual review required for cited evidence [{eid}] before factual use."
                for eid in blocked_eids
            ],
        ).model_dump()
        ver = verify_qa_response(
            blocked_resp, evidence_map, canonical_texts_by_paper=canonical_texts_by_paper
        )
        return {
            "post_safeguard_qa_response": blocked_resp,
            "visual_review_blocked": True,
            "blocked_evidence_ids": blocked_eids,
            "blocked_metadata": blocked_meta,
            "citation_verification": ver,
        }

    ver = verify_qa_response(
        qa_response, evidence_map, canonical_texts_by_paper=canonical_texts_by_paper
    )
    if not ver["all_claims_supported"]:
        rej_resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=["Generated answer failed claim-level citation verification."],
        ).model_dump()
        return {
            "post_safeguard_qa_response": rej_resp,
            "visual_review_blocked": False,
            "blocked_evidence_ids": [],
            "blocked_metadata": [],
            "citation_verification": ver,
        }

    return {
        "post_safeguard_qa_response": qa_response,
        "visual_review_blocked": False,
        "blocked_evidence_ids": [],
        "blocked_metadata": [],
        "citation_verification": ver,
    }


def run_v3_grounded_qa(
    question: str,
    retrieved_passages: list[dict],
    llm: LLMService,
    canonical_texts_by_paper: dict[str, str] | None = None,
) -> dict:
    """
    End-to-end experimental V3 grounded QA with strict separation between
    retrieved candidates and generation-eligible evidence.
    """
    ctx = prepare_v3_generation_context(retrieved_passages)
    ev_map = ctx["eligible_evidence_map"]
    ev_blocks = ctx["evidence_blocks_text"]
    base_diag = {
        "retrieved_candidates": ctx["retrieved_candidates"],
        "supplied_to_llm_evidence": ctx["supplied_to_llm_evidence"],
        "eligible_evidence_ids": ctx["eligible_evidence_ids"],
        "withheld_for_visual_review": ctx["withheld_for_visual_review"],
        "evidence_map": ev_map,
    }

    # If no eligible evidence remains after withholding unverified extractions, abstain without calling LLM
    if not ev_map:
        abst_resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=(
                ["All retrieved passages require visual review; no eligible evidence for generation."]
                if ctx["withheld_for_visual_review"]
                else []
            ),
        ).model_dump()
        sg = apply_v3_visual_review_safeguard(abst_resp, ev_map, canonical_texts_by_paper)
        return {
            **base_diag,
            "raw_model_output": None,
            "used_evidence_ids": [],
            "safeguard_decision": "abstained_no_eligible_evidence",
            "execution_error": None,
            **sg,
            "visual_review_blocked": bool(ctx["withheld_for_visual_review"]),
        }

    user_prompt = (
        f"\nQUESTION:\n{question}\n\nAVAILABLE EVIDENCE:\n{ev_blocks}\n"
        "Answer using only the supplied evidence.\n"
    )

    try:
        raw_output = llm.generate(QA_SYSTEM_PROMPT, user_prompt).strip()
    except LLMServiceError as exc:
        err_resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=[f"LLMServiceError: {exc}"],
        ).model_dump()
        return {
            **base_diag,
            "raw_model_output": None,
            "used_evidence_ids": [],
            "safeguard_decision": "execution_error",
            "post_safeguard_qa_response": err_resp,
            "visual_review_blocked": False,
            "blocked_evidence_ids": [],
            "blocked_metadata": [],
            "citation_verification": verify_qa_response(
                err_resp, ev_map, canonical_texts_by_paper=canonical_texts_by_paper
            ),
            "execution_error": str(exc),
        }

    if raw_output == INSUFFICIENT_EVIDENCE_RESPONSE:
        abs_resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=[],
        ).model_dump()
        sg = apply_v3_visual_review_safeguard(abs_resp, ev_map, canonical_texts_by_paper)
        return {
            **base_diag,
            "raw_model_output": raw_output,
            "used_evidence_ids": [],
            "safeguard_decision": "model_explicitly_abstained",
            "execution_error": None,
            **sg,
        }

    refs = EVIDENCE_REF_RE.findall(raw_output)
    if not refs:
        rej = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=["The generated answer did not reference any evidence."],
        ).model_dump()
        sg = apply_v3_visual_review_safeguard(rej, ev_map, canonical_texts_by_paper)
        return {
            **base_diag,
            "raw_model_output": raw_output,
            "used_evidence_ids": [],
            "safeguard_decision": "rejected_missing_or_invalid_citations",
            "execution_error": None,
            **sg,
        }

    used: list[str] = []
    cit_errors: list[str] = []
    for ref in refs:
        eid = f"E{ref}"
        if eid not in ev_map:
            cit_errors.append(f"Unknown evidence reference [{eid}].")
        elif eid not in used:
            used.append(eid)

    if cit_errors:
        rej = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=cit_errors,
        ).model_dump()
        sg = apply_v3_visual_review_safeguard(rej, ev_map, canonical_texts_by_paper)
        return {
            **base_diag,
            "raw_model_output": raw_output,
            "used_evidence_ids": used,
            "safeguard_decision": "rejected_missing_or_invalid_citations",
            "execution_error": None,
            **sg,
        }

    citations = [
        Citation(
            evidence_id=eid,
            paper_id=ev_map[eid]["paper_id"],
            section=ev_map[eid]["section"],
            page=ev_map[eid]["page"],
            chunk_id=ev_map[eid]["chunk_id"],
        )
        for eid in used
    ]
    pre_safeguard = QAResponse(
        answer=raw_output,
        citations=citations,
        insufficient_evidence=False,
        citation_errors=[],
    ).model_dump()
    sg = apply_v3_visual_review_safeguard(pre_safeguard, ev_map, canonical_texts_by_paper)
    decision = (
        "allowed"
        if not sg["post_safeguard_qa_response"]["insufficient_evidence"]
        else "rejected_unsupported_claims"
    )
    return {
        **base_diag,
        "raw_model_output": raw_output,
        "used_evidence_ids": used,
        "safeguard_decision": decision,
        "execution_error": None,
        **sg,
    }


def measure_v3_review_flag_coverage(chunks: list[dict]) -> dict:
    """Measure verified vs requires_visual_review counts by chunk type."""
    by_type: dict[str, dict[str, int]] = {}
    for c in chunks:
        ctype = c.get("type", "text")
        status = c.get("evidence_review_status") or (
            "requires_visual_review" if c.get("requires_visual_review") else "verified"
        )
        by_type.setdefault(ctype, {"total": 0, "verified": 0, "requires_visual_review": 0, "visually_verified": 0})
        by_type[ctype]["total"] += 1
        by_type[ctype][status] = by_type[ctype].get(status, 0) + 1
    total = len(chunks)
    flagged = sum(v["requires_visual_review"] for v in by_type.values())
    return {
        "total_chunks": total,
        "flagged_chunks": flagged,
        "verified_chunks": total - flagged,
        "flagged_fraction": round(flagged / total, 4) if total else 0.0,
        "by_type": by_type,
    }
