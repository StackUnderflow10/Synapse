"""
Claim-Level Citation & Quote Verification (debug/qa_citation_verifier.py).

Verifies generated QA answers against retrieved evidence passages and canonical
extracted paper texts (`benchmark/extracted/<paper_id>.txt`). Marks any claim
that lacks valid citations, fails quote verification, mismatches paper/page/section
metadata, or introduces unsupported numbers as unsupported.
"""
import re
import unicodedata

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from app.schemas.answer import QAResponse

CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")
EVIDENCE_REF_RE = re.compile(r"\[E(\d+)\]")
QUOTED_TEXT_RE = re.compile(r'["\u201c]([^"\u201d]{8,})["\u201d]')
DOC_REF_RE = re.compile(
    r"\b(?:Table|Tables|Figure|Figures|Fig\.?|Equation|Equations|Eq\.?|"
    r"Section|Sections|Sec\.?|Appendix|Algorithm|Alg\.?|Theorem|Lemma|"
    r"Proposition|Corollary)\s*\(?\s*[A-Za-z]?\d+(?:\.\d+)*\s*\)?",
    re.IGNORECASE,
)
NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:[.,]\d+)?%?)(?![A-Za-z0-9_])")
WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "that", "this", "these", "those",
    "as", "at", "from", "it", "its", "which", "when", "where", "how", "what",
})


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def split_claims(answer_text: str) -> list[str]:
    """Split an answer into non-empty sentence-level claims."""
    stripped = answer_text.strip()
    if not stripped or stripped == INSUFFICIENT_EVIDENCE_RESPONSE:
        return []
    parts = [p.strip() for p in CLAIM_SPLIT_RE.split(stripped) if p.strip()]
    return parts or [stripped]


def _extract_claim_numbers(claim_text: str) -> list[str]:
    cleaned = EVIDENCE_REF_RE.sub("", claim_text)
    cleaned = DOC_REF_RE.sub("", cleaned)
    return NUMBER_TOKEN_RE.findall(cleaned)


def _content_overlap_ratio(claim_text: str, evidence_text: str) -> float:
    c_no_ref = EVIDENCE_REF_RE.sub("", claim_text).lower()
    c_tokens = [t for t in WORD_TOKEN_RE.findall(c_no_ref) if t not in _STOPWORDS and len(t) > 2]
    if not c_tokens:
        return 1.0
    e_tokens = set(WORD_TOKEN_RE.findall(evidence_text.lower()))
    hits = sum(1 for t in c_tokens if t in e_tokens)
    return hits / len(c_tokens)


def verify_qa_response(
    qa_response: dict,
    evidence_map: dict[str, dict],
    canonical_texts_by_paper: dict[str, str] | None = None,
    min_lexical_overlap: float = 0.25,
) -> dict:
    """
    Verify a structured QA response at schema, citation, quote, metadata,
    and claim-support levels.
    """
    schema_errors = []
    try:
        validated = QAResponse.model_validate(qa_response)
    except Exception as exc:
        schema_errors.append(str(exc))
        return {
            "schema_valid": False,
            "schema_errors": schema_errors,
            "verification_status": "schema_invalid",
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
            "all_claims_supported": False,
            "heuristic_note": "Lexical overlap is a heuristic proxy only, not semantic entailment verification.",
        }

    if validated.insufficient_evidence or validated.answer.strip() == INSUFFICIENT_EVIDENCE_RESPONSE:
        return {
            "schema_valid": True,
            "schema_errors": [],
            "verification_status": "not_applicable",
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
            "heuristic_note": "Lexical overlap is a heuristic proxy only, not semantic entailment verification.",
        }

    canonical_texts = canonical_texts_by_paper or {}
    norm_canonical_by_paper = {pid: _norm_ws(txt) for pid, txt in canonical_texts.items()}
    norm_retrieved_all = _norm_ws(
        "\n".join(ev["evidence_text"] for ev in evidence_map.values())
    )
    retrieved_papers = {ev["paper_id"] for ev in evidence_map.values()}

    cited_by_eid = {c.evidence_id: c for c in validated.citations}
    claims = split_claims(validated.answer)

    claim_reports = []
    n_fabricated_quotes = 0
    n_quotes_total = 0
    n_quotes_in_canonical = 0
    n_quotes_in_retrieved = 0
    n_quotes_in_cited = 0
    n_unsupported_numbers = 0
    n_metadata_errors = 0
    n_missing_citation_claims = 0
    n_invalid_eid_claims = 0
    n_heuristic_flagged_claims = 0

    for idx, claim in enumerate(claims, start=1):
        refs = [f"E{m}" for m in EVIDENCE_REF_RE.findall(claim)]
        structural_reasons = []
        heuristic_flags = []

        if not refs:
            structural_reasons.append("missing_citation")
            n_missing_citation_claims += 1

        valid_passages = []
        has_invalid_eid = False
        for eid in dict.fromkeys(refs):
            if eid not in evidence_map:
                structural_reasons.append(f"unknown_evidence_id:{eid}")
                has_invalid_eid = True
                continue
            ev = evidence_map[eid]
            valid_passages.append((eid, ev))

            # Verify Citation metadata matches retrieved passage metadata
            cit_obj = cited_by_eid.get(eid)
            if cit_obj is None:
                structural_reasons.append(f"missing_citation_object:{eid}")
            else:
                if cit_obj.paper_id != ev["paper_id"]:
                    structural_reasons.append(f"paper_mismatch:{eid}:{cit_obj.paper_id}!={ev['paper_id']}")
                    n_metadata_errors += 1
                if cit_obj.page != ev["page"]:
                    structural_reasons.append(f"page_mismatch:{eid}:{cit_obj.page}!={ev['page']}")
                    n_metadata_errors += 1
                if cit_obj.section != ev["section"]:
                    structural_reasons.append(f"section_mismatch:{eid}:{cit_obj.section}!={ev['section']}")
                    n_metadata_errors += 1
                if cit_obj.chunk_id != ev["chunk_id"]:
                    structural_reasons.append(f"chunk_mismatch:{eid}:{cit_obj.chunk_id}!={ev['chunk_id']}")
                    n_metadata_errors += 1

        if has_invalid_eid:
            n_invalid_eid_claims += 1

        combined_ev_text = "\n".join(ev["evidence_text"] for _, ev in valid_passages)
        norm_combined_ev = _norm_ws(combined_ev_text)

        # Quote verification across canonical paper text, retrieved evidence, and cited passage(s)
        quote_checks = []
        for quoted in QUOTED_TEXT_RE.findall(claim):
            n_quotes_total += 1
            norm_q = _norm_ws(quoted)
            in_cited = bool(valid_passages) and bool(norm_q) and (norm_q in norm_combined_ev)
            in_retrieved = bool(norm_q) and (norm_q in norm_retrieved_all)

            target_pids = (
                {ev["paper_id"] for _, ev in valid_passages}
                if valid_passages
                else (retrieved_papers or set(norm_canonical_by_paper.keys()))
            )
            if norm_canonical_by_paper and target_pids:
                in_canonical: bool | None = any(
                    norm_q in norm_canonical_by_paper.get(pid, "")
                    for pid in target_pids
                )
            else:
                in_canonical = None

            if in_canonical:
                n_quotes_in_canonical += 1
            if in_retrieved:
                n_quotes_in_retrieved += 1
            if in_cited:
                n_quotes_in_cited += 1

            # Independent source-presence checks (canonical, retrieved, cited)
            if not in_retrieved and in_canonical is not True:
                status = "fabricated_quote"
                structural_reasons.append(f"fabricated_quote:{quoted[:40]}")
                n_fabricated_quotes += 1
            elif not valid_passages:
                status = "uncited_genuine_quote"
            elif not in_cited:
                if in_canonical is True and not in_retrieved:
                    status = "canonical_only"
                else:
                    status = "quote_not_in_cited_passage"
                structural_reasons.append(f"quote_not_in_cited_passage:{quoted[:40]}")
            elif in_canonical is False:
                status = "retrieved_only_canonical_mismatch"
            else:
                status = "verified_in_canonical_and_retrieved"

            quote_checks.append({
                "quote": quoted,
                "in_canonical": in_canonical,
                "in_retrieved": in_retrieved,
                "in_cited": in_cited,
                "status": status,
            })

        # Unsupported numbers check (document references like Table 6, Figure 4, Eq. 1, Sec. 4.1 are excluded)
        lexical_overlap = None
        if valid_passages:
            ev_numbers = set(NUMBER_TOKEN_RE.findall(combined_ev_text))
            for num in _extract_claim_numbers(claim):
                if num not in ev_numbers:
                    structural_reasons.append(f"unsupported_number:{num}")
                    n_unsupported_numbers += 1

            # Heuristic lexical grounding check (NOT semantic entailment)
            lexical_overlap = _content_overlap_ratio(claim, combined_ev_text)
            if lexical_overlap < min_lexical_overlap:
                heuristic_flags.append(f"heuristic_low_evidence_overlap:{lexical_overlap:.2f}")
                n_heuristic_flagged_claims += 1

        structurally_supported = len(structural_reasons) == 0
        supported = structurally_supported and len(heuristic_flags) == 0
        claim_reports.append({
            "claim_index": idx,
            "claim": claim,
            "cited_evidence_ids": refs,
            "structurally_supported": structurally_supported,
            "supported": supported,
            "structural_failure_reasons": structural_reasons,
            "heuristic_flags": heuristic_flags,
            "lexical_overlap_heuristic": round(lexical_overlap, 4) if lexical_overlap is not None else None,
            "quote_checks": quote_checks,
            "failure_reasons": structural_reasons + heuristic_flags,
        })

    n_supported = sum(1 for r in claim_reports if r["supported"])
    n_structurally_supported = sum(1 for r in claim_reports if r["structurally_supported"])
    n_unsupported = len(claim_reports) - n_supported
    all_supported = len(claim_reports) > 0 and n_unsupported == 0

    return {
        "schema_valid": True,
        "schema_errors": [],
        "verification_status": "all_claims_supported" if all_supported else "has_unsupported_claims",
        "insufficient_evidence": False,
        "claims": claim_reports,
        "n_claims": len(claim_reports),
        "n_supported_claims": n_supported,
        "n_structurally_supported_claims": n_structurally_supported,
        "n_unsupported_claims": n_unsupported,
        "n_missing_citation_claims": n_missing_citation_claims,
        "n_invalid_eid_claims": n_invalid_eid_claims,
        "n_fabricated_quotes": n_fabricated_quotes,
        "n_quotes_total": n_quotes_total,
        "n_quotes_in_canonical": n_quotes_in_canonical,
        "n_quotes_in_retrieved": n_quotes_in_retrieved,
        "n_quotes_in_cited": n_quotes_in_cited,
        "n_unsupported_numbers": n_unsupported_numbers,
        "n_metadata_errors": n_metadata_errors,
        "n_heuristic_flagged_claims": n_heuristic_flagged_claims,
        "all_claims_supported": all_supported,
        "heuristic_note": "Lexical overlap is a heuristic proxy only, not semantic entailment verification.",
    }
