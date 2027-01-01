"""
JSON Schema & Evidence Serialization Helpers (debug/structured_generation/schema.py).
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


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


class SupportedFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact: str = Field(..., min_length=1)
    evidence_id: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)


class EvidenceSufficiencyAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sufficient: bool
    required_facts: list[str]
    supported_facts: list[SupportedFact]
    missing_facts: list[str]
    reason: str | None = None


class RequiredFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class SupportedFactV2_1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(..., min_length=1)
    evidence_id: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)


class EvidenceSufficiencyAssessmentV2_1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_facts: list[RequiredFact]
    supported_facts: list[SupportedFactV2_1]
    missing_fact_ids: list[str]
    reason: str | None = None


class EvidenceSufficiencyAssessmentV2_2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_facts: list[RequiredFact]
    supported_facts: list[SupportedFactV2_1]
    reason: str | None = None


def sanitize_evidence_text(text: str | None) -> str:
    """
    Remove literal NUL bytes (`\\x00`) that can truncate downstream CSV/C-string
    serialization while preserving all other source characters.
    """
    if not text:
        return ""
    return text.replace("\x00", "")


def build_evidence_map(passages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """
    Build a sanitized, NUL-safe `E1..EN` evidence map preserving passage metadata
    (chunk_id, paper_id, page, section, subsection, evidence_type).
    """
    ev_map: dict[str, dict[str, Any]] = {}
    for idx, p in enumerate(passages, start=1):
        eid = f"E{idx}"
        ev_map[eid] = {
            "evidence_id": eid,
            "chunk_id": p["chunk_id"],
            "paper_id": p["paper_id"],
            "page": p.get("page"),
            "section": p.get("section", ""),
            "subsection": p.get("subsection"),
            "evidence_type": p.get("type", "text"),
            "evidence_text": sanitize_evidence_text(p.get("evidence_text") or p.get("text", "")),
        }
    return ev_map


def format_evidence_context(evidence_map: dict[str, dict[str, Any]]) -> str:
    """Format evidence passages deterministically for the LLM prompt."""
    blocks: list[str] = []
    for eid, info in evidence_map.items():
        sec = (
            f"{info['section']} > {info['subsection']}"
            if info.get("subsection")
            else info["section"]
        )
        blocks.append(
            f"\n[{eid}]\nPaper ID: {info['paper_id']}\nSection: {sec}\n"
            f"Page: {info['page']}\nType: {info['evidence_type']}\n\n"
            f"Evidence:\n{info['evidence_text']}\n"
        )
    return "".join(blocks)
