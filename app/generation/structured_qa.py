"""
Experimental Phase 2.2 Structured Claim-and-Evidence QA Pipeline
(app/generation/structured_qa.py).

Gated behind `SYNAPSE_STRUCTURED_QA_ENABLED=true` (disabled by default).
Implements:
  1. Evidence map construction with NUL-byte sanitization (`\\x00` stripped)
  2. Stage A: Required-fact & verbatim quotation assessment (`SUFFICIENCY_ASSESSMENT_PROMPT_v2_2`)
  3. Deterministic application-side fact coverage validation
  4. Stage B: Structured claim generation restricted to Stage A-approved evidence IDs
  5. Backend evidence-ID validation & programmatic `[E#]` citation rendering
  6. Fail-closed abstention on any JSON, evidence-ID, or coverage error.

Note: Exact quotation matching proves text presence only, NOT semantic entailment.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from app.schemas.answer import Citation, QAResponse

EMBEDDED_EID_RE = re.compile(r"\[E\d+\]", re.IGNORECASE)
INVENTED_CITE_RE = re.compile(
    r"(?:\[\d+\]|\(\s*E\d+\s*\)|\[(?:Ref|Source|Cite)\s*\d+\])",
    re.IGNORECASE,
)

_GENERIC_ACRONYMS = frozenset({
    "AI", "ML", "QA", "ID", "VS", "OK", "US", "UK", "EU", "API", "JSON", "PDF",
    "URL", "HTTP", "HTTPS", "NLP", "LLM", "LLMS",
})
_ID_TOKEN_RE = re.compile(r"^(?:E|F)\d+$", re.IGNORECASE)
_DISTINCTIVE_TERM_RE = re.compile(
    r"\b(?:"
    r"[A-Z][a-z]+[A-Z][A-Za-z0-9]*"  # CamelCase / mixed-case: ImageNet, AdamW, LayerNorm
    r"|[A-Z]+[a-z]+[A-Z][A-Za-z0-9]*"  # Mixed acronym: RoPE, CoT
    r"|[a-z]+[A-Z][A-Za-z0-9]*"  # lowerCamel: dModel
    r"|[A-Z]{2,}[A-Za-z0-9]*"  # Acronyms >=2 chars: BLEU, LSTM, GPU, GPUs, NVIDIA
    r"|[A-Za-z]+-\d+"  # Hyphenated versioned names: Llama-3
    r")\b"
)
_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "by", "from", "at", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "what", "which", "who", "whom",
    "when", "where", "why", "how", "many", "much", "does", "do", "did", "can",
    "could", "would", "should", "used", "use", "using", "paper", "model", "models",
})


def _extract_distinctive_terms(text: str | None) -> list[str]:
    if not text:
        return []
    seen: set[str] = set()
    terms: list[str] = []
    for m in _DISTINCTIVE_TERM_RE.findall(text):
        if m.upper() in _GENERIC_ACRONYMS or _ID_TOKEN_RE.match(m):
            continue
        key = m.lower()
        if key not in seen:
            seen.add(key)
            terms.append(m)
    return terms


def _extract_content_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def _term_in_text(term: str, text: str) -> bool:
    return bool(
        re.search(
            rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])",
            text,
            re.IGNORECASE,
        )
    )


class StructuredClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)
    evidence_ids: list[str]
    confidence: Literal["high", "medium", "low"]


class StructuredAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abstain: bool
    abstention_reason: str | None = None
    claims: list[StructuredClaim]


class RequiredFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class SupportedFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(..., min_length=1)
    evidence_id: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)


class EvidenceSufficiencyAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_facts: list[RequiredFact]
    supported_facts: list[SupportedFact]
    reason: str | None = None


SUFFICIENCY_ASSESSMENT_PROMPT_v2_2 = """You are Synapse, an evidence-sufficiency auditor.

Your task is to list the specific facts required to answer the user's QUESTION and match each supported fact against AVAILABLE EVIDENCE.
Do NOT output a sufficiency boolean or a missing-fact ID list; the application computes coverage deterministically from your validated quotations.

Return ONLY a single valid JSON object with these fields:
- "required_facts": non-empty array of {"fact_id": "F1", "description": "..."} naming each specific fact needed (always include the specific model, method, dataset, or metric named in the QUESTION).
- "supported_facts": array of {"fact_id": "F1", "evidence_id": "E#", "quote": "..."} ONLY for required facts directly supported by AVAILABLE EVIDENCE.
  - "fact_id" must match an ID in "required_facts".
  - "evidence_id" must be an exact passage ID from AVAILABLE EVIDENCE (e.g. "E1").
  - "quote" MUST be an exact character-for-character substring copied verbatim from that passage.
- "reason": brief explanation if any required fact is missing or unsupported, otherwise null.

STRICT RULES:
1. Never use external knowledge. If the QUESTION asks about an entity, model, dataset, or metric not present in AVAILABLE EVIDENCE, omit it from "supported_facts" and explain in "reason". Do NOT attach a quote about a different entity.
2. Never invent evidence IDs or alter characters in a verbatim quote.
"""

STRUCTURED_QA_SYSTEM_PROMPT_v2 = """You are Synapse, an AI research paper assistant.

Answer the user's QUESTION using ONLY the approved passages in AVAILABLE EVIDENCE.
Return ONLY a single valid JSON object with these fields:
- "abstain": boolean (false when answering from evidence; true if the answer cannot be derived from the approved passages)
- "abstention_reason": string or null
- "claims": array of claim objects (empty array [] when "abstain" is true). Each claim object must contain:
  - "claim_id": string ("C1", "C2", ...)
  - "statement": string containing one atomic factual claim derived directly from the approved evidence (do NOT copy instructions or placeholder text)
  - "evidence_ids": non-empty array of exact IDs from AVAILABLE EVIDENCE (e.g. ["E2"])
  - "confidence": one of "high", "medium", or "low"

STRICT RULES:
1. Write specific factual statements that directly answer the QUESTION; never repeat schema descriptions.
2. Do NOT embed [E#] markers, bracketed numbers, or section references formatted like [E2] inside "statement".
3. Cite ONLY exact IDs present in AVAILABLE EVIDENCE.
4. Preserve exact numbers, equations, and table row/column relationships.
5. Do not extrapolate beyond what the approved passages explicitly state.
"""


def sanitize_evidence_text(text: str | None) -> str:
    """Strip literal NUL bytes (`\\x00`) that can truncate downstream serialization."""
    if not text:
        return ""
    return text.replace("\x00", "")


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


def build_evidence_map_from_retriever_passages(
    passages: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Convert `PaperRetriever.retrieve()` passages into a sanitized `E1..EN` map."""
    ev_map: dict[str, dict[str, Any]] = {}
    for idx, passage in enumerate(passages, start=1):
        eid = f"E{idx}"
        chunk_id = passage.get("chunk_id")
        if not chunk_id:
            return {}, [f"Retrieved passage {eid} has no chunk ID."]
        meta = passage["metadata"]
        ev_map[eid] = {
            "evidence_id": eid,
            "chunk_id": chunk_id,
            "paper_id": meta["paper_id"],
            "section": meta["section"],
            "page": meta["page"],
            "evidence_text": sanitize_evidence_text(passage.get("text", "")),
        }
    return ev_map, []


def format_evidence_blocks(evidence_map: dict[str, dict[str, Any]]) -> str:
    blocks = []
    for eid, info in evidence_map.items():
        blocks.append(
            f"\n[{eid}]\nPaper ID: {info['paper_id']}\n"
            f"Section: {info['section']}\nPage: {info['page']}\n\n"
            f"Evidence:\n{info['evidence_text']}\n"
        )
    return "".join(blocks)


def validate_sufficiency_assessment(
    raw_output: str | None,
    evidence_map: dict[str, dict[str, Any]],
    question: str | None = None,
) -> dict[str, Any]:
    """Deterministic application-derived fact coverage + entity/lexical check (Stage A)."""
    res: dict[str, Any] = {
        "sufficiency_json_valid": False,
        "sufficiency_passed": False,
        "approved_evidence_ids": [],
        "derived_missing_fact_ids": [],
        "rejection_reason": None,
        "semantic_support_status": "unverified_quote_and_lexical_check_only",
    }
    if not raw_output or not raw_output.strip():
        res["rejection_reason"] = "Stage A returned empty output."
        return res

    try:
        raw_obj = json.loads(_strip_optional_json_fence(raw_output))
        parsed = EvidenceSufficiencyAssessment.model_validate(raw_obj)
    except (json.JSONDecodeError, ValidationError) as exc:
        res["rejection_reason"] = f"Stage A invalid JSON/schema: {exc}"
        return res

    res["sufficiency_json_valid"] = True
    if not parsed.required_facts:
        res["rejection_reason"] = "Stage A specified no required facts."
        return res

    req_ids: list[str] = []
    req_id_set: set[str] = set()
    req_desc_by_id: dict[str, str] = {}
    seen_descs: set[str] = set()
    for rf in parsed.required_facts:
        fid = rf.fact_id.strip()
        desc_raw = rf.description.strip()
        desc = desc_raw.lower()
        if fid in req_id_set:
            res["rejection_reason"] = f"Duplicate required fact_id: {fid}"
            return res
        if desc in seen_descs:
            res["rejection_reason"] = f"Duplicate required fact description: {rf.description}"
            return res
        req_id_set.add(fid)
        req_ids.append(fid)
        req_desc_by_id[fid] = desc_raw
        seen_descs.add(desc)

    errors: list[str] = []
    covered: set[str] = set()
    approved_eids: list[str] = []
    seen_tuples: set[tuple[str, str, str]] = set()

    for idx, sf in enumerate(parsed.supported_facts, start=1):
        fid = sf.fact_id.strip()
        eid = sf.evidence_id.strip()
        quote = sanitize_evidence_text(sf.quote)
        if fid not in req_id_set:
            errors.append(f"Support {idx} references unknown fact_id {fid}.")
            continue
        tup = (fid, eid, quote)
        if tup in seen_tuples:
            errors.append(f"Duplicate support entry for {fid}/{eid}.")
            continue
        seen_tuples.add(tup)
        if eid not in evidence_map:
            errors.append(f"Support {idx} references unknown evidence_id {eid}.")
            continue
        passage_text = evidence_map[eid]["evidence_text"]
        if not quote or quote not in passage_text:
            errors.append(f"Support {idx} quote is not an exact substring of {eid}.")
            continue

        # 1. Fact-level distinctive entity/term check
        fact_desc = req_desc_by_id[fid]
        missing_terms = [
            t for t in _extract_distinctive_terms(fact_desc)
            if not _term_in_text(t, passage_text)
        ]
        if missing_terms:
            res["semantic_support_status"] = "rejected_entity_mismatch"
            errors.append(f"Support {idx} entity mismatch for {fid}: {missing_terms} not in {eid}.")
            continue

        # 2. Fact-level lexical content-token overlap check
        fact_tokens = _extract_content_tokens(fact_desc)
        if fact_tokens and not (fact_tokens & _extract_content_tokens(passage_text)):
            res["semantic_support_status"] = "rejected_lexical_mismatch"
            errors.append(f"Support {idx} lexical mismatch for {fid}: no content overlap with {eid}.")
            continue

        covered.add(fid)
        if eid not in approved_eids:
            approved_eids.append(eid)

    missing = [fid for fid in req_ids if fid not in covered]
    res["derived_missing_fact_ids"] = missing
    if errors:
        res["rejection_reason"] = "; ".join(errors)
        return res
    if missing:
        res["rejection_reason"] = f"Insufficient evidence for required facts: {missing}"
        return res

    # 3. Question-level distinctive entity/term guard across approved passages
    if question:
        combined_approved = "\n".join(evidence_map[eid]["evidence_text"] for eid in approved_eids)
        missing_q_terms = [
            t for t in _extract_distinctive_terms(question)
            if not _term_in_text(t, combined_approved)
        ]
        if missing_q_terms:
            res["semantic_support_status"] = "rejected_question_entity_mismatch"
            res["rejection_reason"] = (
                f"Question entity/term mismatch: {missing_q_terms} not found in approved passages."
            )
            return res

    res["sufficiency_passed"] = True
    res["approved_evidence_ids"] = approved_eids
    return res


def validate_and_render_structured_answer(
    raw_output: str | None,
    approved_evidence_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate Stage B structured claims and render `[E#]` markers programmatically."""
    if not raw_output or not raw_output.strip():
        return {"valid": False, "abstained": True, "errors": ["Stage B returned empty output."]}

    try:
        raw_obj = json.loads(_strip_optional_json_fence(raw_output))
        parsed = StructuredAnswer.model_validate(raw_obj)
    except (json.JSONDecodeError, ValidationError) as exc:
        return {"valid": False, "abstained": True, "errors": [f"Stage B invalid JSON/schema: {exc}"]}

    if parsed.abstain:
        if parsed.claims:
            return {"valid": False, "abstained": True, "errors": ["Abstention returned non-empty claims."]}
        return {"valid": True, "abstained": True, "errors": []}

    if not parsed.claims:
        return {"valid": False, "abstained": True, "errors": ["Non-abstention returned empty claims."]}

    errors: list[str] = []
    used_eids: list[str] = []
    rendered_parts: list[str] = []

    for c in parsed.claims:
        stmt = c.statement.strip()
        if EMBEDDED_EID_RE.search(stmt) or INVENTED_CITE_RE.search(stmt):
            errors.append(f"{c.claim_id} contains embedded or invented citation markers.")
        if not c.evidence_ids:
            errors.append(f"{c.claim_id} has no evidence_ids.")
            continue
        seen_in_claim: set[str] = set()
        for eid in c.evidence_ids:
            if eid in seen_in_claim:
                errors.append(f"{c.claim_id} has duplicate evidence_id {eid}.")
            seen_in_claim.add(eid)
            if eid not in approved_evidence_map:
                errors.append(f"{c.claim_id} references unapproved/unknown evidence_id {eid}.")
            elif eid not in used_eids:
                used_eids.append(eid)

        markers = " ".join(f"[{eid}]" for eid in c.evidence_ids)
        if stmt.endswith((".", "!", "?")):
            rendered_parts.append(f"{stmt[:-1]} {markers}{stmt[-1]}")
        else:
            rendered_parts.append(f"{stmt} {markers}.")

    if errors:
        return {"valid": False, "abstained": True, "errors": errors}

    citations = [
        Citation(
            evidence_id=eid,
            paper_id=approved_evidence_map[eid]["paper_id"],
            section=approved_evidence_map[eid]["section"],
            page=approved_evidence_map[eid]["page"],
            chunk_id=approved_evidence_map[eid]["chunk_id"],
        )
        for eid in used_eids
    ]
    return {
        "valid": True,
        "abstained": False,
        "answer": " ".join(rendered_parts),
        "citations": citations,
        "errors": [],
    }


def run_structured_qa_pipeline(
    question: str,
    passages: list[dict[str, Any]],
    llm: Any,
) -> dict[str, Any]:
    """
    Execute the Phase 2.2 two-stage structured QA pipeline and return a
    backward-compatible `QAResponse.model_dump()` dict. Never falls back to
    unverified free-text generation on failure.
    """
    def _fail(errors: list[str] | None = None) -> dict[str, Any]:
        return QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=errors or [],
        ).model_dump()

    ev_map, map_errors = build_evidence_map_from_retriever_passages(passages)
    if map_errors:
        return _fail(map_errors)

    # Stage A: Evidence sufficiency assessment
    prompt_a = (
        f"\nQUESTION:\n{question}\n\nAVAILABLE EVIDENCE:\n{format_evidence_blocks(ev_map)}\n"
        "Return only valid JSON listing required_facts and supported_facts with verbatim quotes.\n"
    )
    try:
        raw_a = llm.generate(
            SUFFICIENCY_ASSESSMENT_PROMPT_v2_2,
            prompt_a,
            format=EvidenceSufficiencyAssessment.model_json_schema(),
        )
    except Exception as exc:
        return _fail([f"Stage A LLM error: {exc}"])

    suff = validate_sufficiency_assessment(raw_a, ev_map, question=question)
    if not suff["sufficiency_passed"]:
        return _fail([suff["rejection_reason"]] if suff["rejection_reason"] else [])

    # Stage B: Structured claim generation restricted to Stage A-approved evidence IDs
    approved_map = {eid: ev_map[eid] for eid in suff["approved_evidence_ids"]}
    prompt_b = (
        f"\nQUESTION:\n{question}\n\nAVAILABLE EVIDENCE:\n{format_evidence_blocks(approved_map)}\n"
        "Return only valid JSON matching the required schema.\n"
    )
    try:
        raw_b = llm.generate(
            STRUCTURED_QA_SYSTEM_PROMPT_v2,
            prompt_b,
            format=StructuredAnswer.model_json_schema(),
        )
    except Exception as exc:
        return _fail([f"Stage B LLM error: {exc}"])

    rendered = validate_and_render_structured_answer(raw_b, approved_map)
    if not rendered["valid"] or rendered["abstained"]:
        return _fail(rendered.get("errors"))

    return QAResponse(
        answer=rendered["answer"],
        citations=rendered["citations"],
        insufficient_evidence=False,
        citation_errors=[],
    ).model_dump()
