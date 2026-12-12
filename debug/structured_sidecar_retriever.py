"""
Isolated Experimental Structured-Sidecar Retriever (debug/structured_sidecar_retriever.py).

Combines:
  1. Primary V2 prose retrieval (Hybrid RRF over PaperChunkerV2 chunks)
  2. Independent V3.1-Enriched structured sidecar retrieval (Hybrid RRF over
     `layer == "structured"` chunks indexed on `search_text`)
  3. Fail-closed visual-review eligibility gate (`_check_review_eligibility`)
  4. Deterministic context-word budget and `evidence_text`-only LLM exposure.

Does NOT modify V1/V2 production code or existing V3/V3.1 ablation outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from debug.v3_retrieval_safeguards import _check_review_eligibility

TOKEN_COUNTER_METHOD = "deterministic_subword_unit_proxy_v1"
_SUBWORD_PROXY_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def count_words(text: str) -> int:
    """Deterministic word counter."""
    return len((text or "").split())


def estimate_context_tokens(text: str) -> int:
    """
    Deterministic subword-unit proxy for model token counting when the exact
    Qwen2.5-3B tokenizer is unavailable offline. Counts alphanumeric runs and
    non-whitespace punctuation tokens separately.
    """
    return len(_SUBWORD_PROXY_RE.findall(text or ""))


def format_evidence_block(eid: str, passage: dict[str, Any]) -> str:
    """Exact evidence block format supplied to the QA LLM."""
    sec_label = (
        f"{passage['section']} > {passage['subsection']}"
        if passage.get("subsection")
        else passage.get("section", "")
    )
    return (
        f"\n[{eid}]\nPaper ID: {passage['paper_id']}\n"
        f"Section: {sec_label}\nPage: {passage['page']}\n\n"
        f"Evidence:\n{passage['evidence_text']}\n"
    )


def count_formatted_context_tokens(passages: list[dict[str, Any]]) -> int:
    """Count tokens across the complete formatted evidence context (with IDs and metadata)."""
    if not passages:
        return 0
    blocks = [
        format_evidence_block(p.get("evidence_id") or f"E{idx}", p)
        for idx, p in enumerate(passages, start=1)
    ]
    return estimate_context_tokens("".join(blocks))


@dataclass
class SidecarRetrievalResult:
    """Auditable retrieval & context-assembly record for one question."""

    question_id: str
    paper_id: str
    v2_candidates: list[dict[str, Any]] = field(default_factory=list)
    sidecar_candidates: list[dict[str, Any]] = field(default_factory=list)
    withheld_sidecar_candidates: list[dict[str, Any]] = field(default_factory=list)
    selected_passages: list[dict[str, Any]] = field(default_factory=list)
    candidate_audit: list[dict[str, Any]] = field(default_factory=list)
    total_context_words: int = 0
    v2_context_words: int = 0
    sidecar_context_words: int = 0
    budget_words: int = 0
    total_context_tokens: int = 0
    budget_tokens: int = 0
    token_counter_method: str = TOKEN_COUNTER_METHOD


class PaperStructuredSidecarIndex:
    """Per-paper V2 primary + V3.1-Enriched structured sidecar index."""

    def __init__(
        self,
        paper_id: str,
        v2_chunks: list[dict[str, Any]],
        v3_1_chunks: list[dict[str, Any]],
        k_rrf: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        self.paper_id = paper_id
        self.v2_chunks = list(v2_chunks)
        self.v2_by_id = {c["chunk_id"]: c for c in self.v2_chunks}

        self.structured_chunks = [
            c for c in v3_1_chunks if c.get("layer") == "structured"
        ]
        self.structured_by_id = {c["chunk_id"]: c for c in self.structured_chunks}

        self.k_rrf = k_rrf
        self.v2_bm25 = BM25Retriever(self.v2_chunks, k1=bm25_k1, b=bm25_b)
        self.v2_dense = DenseRetriever(self.v2_chunks)
        self.v2_hybrid = HybridRRFRetriever(self.v2_chunks, k_rrf=k_rrf)

        if self.structured_chunks:
            self.sidecar_bm25 = BM25Retriever(self.structured_chunks, k1=bm25_k1, b=bm25_b)
            self.sidecar_dense = DenseRetriever(self.structured_chunks)
            self.sidecar_hybrid = HybridRRFRetriever(self.structured_chunks, k_rrf=k_rrf)
        else:
            self.sidecar_bm25 = None
            self.sidecar_dense = None
            self.sidecar_hybrid = None

    def rank_v2(self, query: str) -> list[dict[str, Any]]:
        """Rank V2 prose chunks using Hybrid RRF."""
        dense_r = self.v2_dense.rank(query)
        bm25_r = self.v2_bm25.rank(query)
        return self.v2_hybrid.fuse(dense_r, bm25_r)

    def rank_sidecar(self, query: str) -> list[dict[str, Any]]:
        """Rank V3.1-Enriched structured chunks (indexed on `search_text`) using Hybrid RRF."""
        if not self.structured_chunks or self.sidecar_hybrid is None:
            return []
        dense_r = self.sidecar_dense.rank(query)
        bm25_r = self.sidecar_bm25.rank(query)
        return self.sidecar_hybrid.fuse(dense_r, bm25_r)


class StructuredSidecarRetriever:
    """
    Assembles generation-eligible evidence passages for:
      - Arm A: V2-only top-k
      - Arm B: V2 primary + fail-closed V3.1-Enriched structured sidecar
      - Arm C: V2 expanded-context control matched to Arm B's context-word budget
    """

    def __init__(
        self,
        primary_k: int = 8,
        sidecar_pool_k: int = 6,
        max_sidecar_chunks: int = 2,
        max_context_words: int = 4000,
    ):
        self.primary_k = primary_k
        self.sidecar_pool_k = sidecar_pool_k
        self.max_sidecar_chunks = max_sidecar_chunks
        self.max_context_words = max_context_words

    @staticmethod
    def _v2_passage(chunk: dict[str, Any], rank: int, score: float, eid: str) -> dict[str, Any]:
        ev_text = chunk.get("evidence_text") or chunk.get("text", "")
        return {
            "evidence_id": eid,
            "chunk_id": chunk["chunk_id"],
            "paper_id": chunk["paper_id"],
            "page": chunk.get("page"),
            "section": chunk.get("section"),
            "subsection": chunk.get("subsection"),
            "type": chunk.get("type", "text"),
            "layer": "v2_prose",
            "rank": rank,
            "score": score,
            "text": ev_text,
            "evidence_text": ev_text,
            "evidence_words": count_words(ev_text),
            "requires_visual_review": False,
            "evidence_review_status": "verified",
            "verification_scope": "automated_prose_extraction",
        }

    @staticmethod
    def _sidecar_passage(chunk: dict[str, Any], rank: int, score: float, eid: str) -> dict[str, Any]:
        # CRITICAL: Only `evidence_text` is exposed to generation, NEVER `search_text`.
        ev_text = chunk["evidence_text"]
        return {
            "evidence_id": eid,
            "chunk_id": chunk["chunk_id"],
            "v3_chunk_id": chunk.get("v3_chunk_id"),
            "paper_id": chunk["paper_id"],
            "page": chunk.get("page"),
            "section": chunk.get("section"),
            "subsection": chunk.get("subsection"),
            "type": chunk.get("type"),
            "layer": "v3_1_structured_sidecar",
            "rank": rank,
            "score": score,
            "text": ev_text,
            "evidence_text": ev_text,
            "evidence_words": count_words(ev_text),
            "requires_visual_review": chunk.get("requires_visual_review"),
            "evidence_review_status": chunk.get("evidence_review_status"),
            "verification_scope": chunk.get("verification_scope", "automated_structured_extraction"),
            "source_bbox": chunk.get("source_bbox"),
            "asset_path": chunk.get("asset_path"),
            "parent_prose_chunk_ids": list(chunk.get("parent_prose_chunk_ids", [])),
        }

    def retrieve_arm_a(
        self,
        question_id: str,
        paper_id: str,
        v2_ranking: list[dict[str, Any]],
        v2_by_id: dict[str, dict[str, Any]],
    ) -> SidecarRetrievalResult:
        """Arm A: V2-only baseline (top `primary_k` Hybrid RRF chunks)."""
        res = SidecarRetrievalResult(
            question_id=question_id,
            paper_id=paper_id,
            v2_candidates=v2_ranking[: self.primary_k],
            budget_words=self.max_context_words,
        )
        for idx, r in enumerate(v2_ranking[: self.primary_k], start=1):
            c = v2_by_id[r["chunk_id"]]
            p = self._v2_passage(c, r["rank"], r.get("score", 0.0), f"E{idx}")
            res.selected_passages.append(p)
            res.v2_context_words += p["evidence_words"]
            res.candidate_audit.append({
                "chunk_id": c["chunk_id"],
                "source_arm": "v2_primary",
                "rank": r["rank"],
                "included": True,
                "reason": "included_v2_primary",
                "evidence_words": p["evidence_words"],
            })
        res.total_context_words = res.v2_context_words
        res.total_context_tokens = count_formatted_context_tokens(res.selected_passages)
        return res

    def retrieve_arm_b(
        self,
        question_id: str,
        paper_id: str,
        v2_ranking: list[dict[str, Any]],
        v2_by_id: dict[str, dict[str, Any]],
        sidecar_ranking: list[dict[str, Any]],
        sidecar_by_id: dict[str, dict[str, Any]],
    ) -> SidecarRetrievalResult:
        """
        Arm B: V2 primary top-k + fail-closed V3.1-Enriched structured sidecar
        within `max_context_words`.
        """
        res = SidecarRetrievalResult(
            question_id=question_id,
            paper_id=paper_id,
            v2_candidates=v2_ranking[: self.primary_k],
            sidecar_candidates=sidecar_ranking[: self.sidecar_pool_k],
            budget_words=self.max_context_words,
        )

        chosen_v2: list[dict[str, Any]] = []
        used_words = 0
        for r in v2_ranking[: self.primary_k]:
            c = v2_by_id[r["chunk_id"]]
            ev_words = count_words(c.get("evidence_text") or c.get("text", ""))
            if used_words + ev_words <= self.max_context_words or not chosen_v2:
                chosen_v2.append((r, c, ev_words))
                used_words += ev_words
                res.v2_context_words += ev_words
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v2_primary",
                    "rank": r["rank"],
                    "included": True,
                    "reason": "included_v2_primary",
                    "evidence_words": ev_words,
                })
            else:
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v2_primary",
                    "rank": r["rank"],
                    "included": False,
                    "reason": "excluded_over_budget",
                    "evidence_words": ev_words,
                })

        chosen_sidecar: list[tuple[dict[str, Any], dict[str, Any], int]] = []
        seen_ev_texts = {
            (c.get("evidence_text") or c.get("text", "")).strip()
            for _, c, _ in chosen_v2
        }

        for r in sidecar_ranking[: self.sidecar_pool_k]:
            c = sidecar_by_id[r["chunk_id"]]
            eligible, reason = _check_review_eligibility(
                c.get("requires_visual_review"),
                c.get("evidence_review_status"),
            )
            ev_text = c["evidence_text"]
            ev_words = count_words(ev_text)

            if not eligible:
                withheld_rec = {
                    "chunk_id": c["chunk_id"],
                    "type": c.get("type"),
                    "page": c.get("page"),
                    "rank": r["rank"],
                    "requires_visual_review": c.get("requires_visual_review"),
                    "evidence_review_status": c.get("evidence_review_status"),
                    "withheld_reason": reason,
                    "source_bbox": c.get("source_bbox"),
                    "asset_path": c.get("asset_path"),
                }
                res.withheld_sidecar_candidates.append(withheld_rec)
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v3_1_sidecar",
                    "rank": r["rank"],
                    "included": False,
                    "reason": f"withheld_visual_review:{reason}",
                    "evidence_words": ev_words,
                })
                continue

            if len(chosen_sidecar) >= self.max_sidecar_chunks:
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v3_1_sidecar",
                    "rank": r["rank"],
                    "included": False,
                    "reason": "excluded_sidecar_limit",
                    "evidence_words": ev_words,
                })
                continue

            if ev_text.strip() in seen_ev_texts:
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v3_1_sidecar",
                    "rank": r["rank"],
                    "included": False,
                    "reason": "excluded_duplicate",
                    "evidence_words": ev_words,
                })
                continue

            if used_words + ev_words > self.max_context_words:
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v3_1_sidecar",
                    "rank": r["rank"],
                    "included": False,
                    "reason": "excluded_over_budget",
                    "evidence_words": ev_words,
                })
                continue

            chosen_sidecar.append((r, c, ev_words))
            seen_ev_texts.add(ev_text.strip())
            used_words += ev_words
            res.sidecar_context_words += ev_words
            res.candidate_audit.append({
                "chunk_id": c["chunk_id"],
                "source_arm": "v3_1_sidecar",
                "rank": r["rank"],
                "included": True,
                "reason": "included_sidecar_eligible",
                "evidence_words": ev_words,
            })

        eid_num = 1
        for r, c, _ in chosen_v2:
            res.selected_passages.append(
                self._v2_passage(c, r["rank"], r.get("score", 0.0), f"E{eid_num}")
            )
            eid_num += 1
        for r, c, _ in chosen_sidecar:
            res.selected_passages.append(
                self._sidecar_passage(c, r["rank"], r.get("score", 0.0), f"E{eid_num}")
            )
            eid_num += 1

        res.total_context_words = used_words
        res.total_context_tokens = count_formatted_context_tokens(res.selected_passages)
        return res

    def retrieve_arm_c_matched_budget(
        self,
        question_id: str,
        paper_id: str,
        v2_ranking: list[dict[str, Any]],
        v2_by_id: dict[str, dict[str, Any]],
        target_budget_words: int,
        target_budget_tokens: int | None = None,
    ) -> SidecarRetrievalResult:
        """
        Arm C: V2 expanded-context control matched to Arm B's formatted context
        token budget (when `target_budget_tokens` is provided) or word budget.
        Always includes at least `primary_k` chunks.
        """
        effective_words = max(target_budget_words, 0)
        effective_tokens = max(target_budget_tokens, 0) if target_budget_tokens is not None else 0
        res = SidecarRetrievalResult(
            question_id=question_id,
            paper_id=paper_id,
            budget_words=effective_words,
            budget_tokens=effective_tokens,
        )
        used_words = 0
        for idx, r in enumerate(v2_ranking, start=1):
            c = v2_by_id[r["chunk_id"]]
            ev_words = count_words(c.get("evidence_text") or c.get("text", ""))
            candidate_p = self._v2_passage(c, r["rank"], r.get("score", 0.0), f"E{len(res.selected_passages) + 1}")
            within_budget = (
                (count_formatted_context_tokens(res.selected_passages + [candidate_p]) <= effective_tokens)
                if target_budget_tokens is not None
                else (used_words + ev_words <= effective_words)
            )
            if idx <= self.primary_k or within_budget:
                res.selected_passages.append(candidate_p)
                res.v2_candidates.append(r)
                used_words += ev_words
                res.v2_context_words += ev_words
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v2_expanded_control",
                    "rank": r["rank"],
                    "included": True,
                    "reason": "included_v2_primary" if idx <= self.primary_k else "included_v2_budget_match",
                    "evidence_words": ev_words,
                })
            else:
                res.candidate_audit.append({
                    "chunk_id": c["chunk_id"],
                    "source_arm": "v2_expanded_control",
                    "rank": r["rank"],
                    "included": False,
                    "reason": "excluded_over_budget",
                    "evidence_words": ev_words,
                })
                break
        res.total_context_words = used_words
        res.total_context_tokens = count_formatted_context_tokens(res.selected_passages)
        return res
