"""
Isolated Phase 2 Development Experiment on Paper 1706.03762
(debug/structured_generation/run_dev_1706_phase2.py).

Compares:
  - Arm A: Phase 1 single-stage structured generation (`STRUCTURED_QA_SYSTEM_PROMPT_v1`)
  - Arm B: Phase 2 two-stage evidence-sufficiency-first structured generation
           (Stage A: `SUFFICIENCY_ASSESSMENT_PROMPT_v1` -> Stage B: `STRUCTURED_QA_SYSTEM_PROMPT_v2`
            restricted to Stage A-approved evidence IDs)

Both arms use identical model (`qwen2.5:3b`), identical decoding options
(`LLMService.DEFAULT_OPTIONS`), identical V2 Hybrid RRF@8 contexts, and the
same 14 development questions on `1706.03762`.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.generation.llm import LLMService
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2
from debug.structured_generation.prompts import (
    STRUCTURED_QA_PROMPT_SHA256,
    STRUCTURED_QA_SYSTEM_PROMPT_VERSION,
    STRUCTURED_QA_SYSTEM_PROMPT_v1,
    STRUCTURED_QA_SYSTEM_PROMPT_v2,
    STRUCTURED_QA_SYSTEM_PROMPT_v2_VERSION,
    STRUCTURED_QA_v2_PROMPT_SHA256,
    SUFFICIENCY_ASSESSMENT_PROMPT_VERSION,
    SUFFICIENCY_ASSESSMENT_PROMPT_v1,
    SUFFICIENCY_PROMPT_SHA256,
)
from debug.structured_generation.run_dev_1706_experiment import (
    DEV_PDF,
    DEV_QUESTIONS_1706,
    MODEL_NAME,
    PAPER_ID,
)
from debug.structured_generation.schema import (
    EvidenceSufficiencyAssessment,
    StructuredAnswer,
    build_evidence_map,
    format_evidence_context,
    sanitize_evidence_text,
)
from debug.structured_generation.validator import (
    parse_and_validate_structured_output,
    validate_sufficiency_assessment,
)

PLACEHOLDER_SNIPPET = "Concise atomic factual claim supported by the cited passage"


def _call_ollama_schema(
    llm: LLMService,
    system_prompt: str,
    user_prompt: str,
    schema_dict: dict[str, Any],
) -> tuple[str | None, str | None, float]:
    t0 = time.perf_counter()
    try:
        resp = llm.client.chat(
            model=llm.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=schema_dict,
            options=llm.options,
            keep_alive=llm.keep_alive,
            stream=False,
        )
        return resp["message"]["content"].strip(), None, round(time.perf_counter() - t0, 3)
    except Exception as exc:
        return None, str(exc), round(time.perf_counter() - t0, 3)


def run_phase2_experiment(out_dir: Path | None = None) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = Path(f"benchmark/outputs/dev_structured_gen_phase2_1706_03762_{ts}")
    out_dir.mkdir(parents=True, exist_ok=False)

    _, v2_chunks = build_paper_chunks_v2(PAPER_ID, DEV_PDF)
    chunks_by_id = {c["chunk_id"]: c for c in v2_chunks}

    bm25 = BM25Retriever(v2_chunks, k1=1.5, b=0.75)
    dense = DenseRetriever(v2_chunks)
    hybrid = HybridRRFRetriever(v2_chunks, k_rrf=60)
    llm = LLMService(model=MODEL_NAME)

    answer_schema = StructuredAnswer.model_json_schema()
    suff_schema = EvidenceSufficiencyAssessment.model_json_schema()

    records: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []

    for q in DEV_QUESTIONS_1706:
        qid = q["id"]
        query = q["question"]
        ranked = hybrid.fuse(dense.rank(query), bm25.rank(query))[:8]
        passages = [
            {
                **chunks_by_id[r["chunk_id"]],
                "evidence_text": sanitize_evidence_text(
                    chunks_by_id[r["chunk_id"]].get("evidence_text")
                    or chunks_by_id[r["chunk_id"]].get("text", "")
                ),
            }
            for r in ranked
        ]
        ev_map = build_evidence_map(passages)
        ev_context = format_evidence_context(ev_map)

        # Arm A: Phase 1 single-stage structured generation
        user_prompt_a = (
            f"\nQUESTION:\n{query}\n\nAVAILABLE EVIDENCE:\n{ev_context}\n"
            "Return only valid JSON matching the required schema.\n"
        )
        raw_a, err_a, lat_a = _call_ollama_schema(
            llm, STRUCTURED_QA_SYSTEM_PROMPT_v1, user_prompt_a, answer_schema
        )
        val_a = parse_and_validate_structured_output(raw_a, ev_map)

        # Arm B: Stage A sufficiency assessment
        user_prompt_suff = (
            f"\nQUESTION:\n{query}\n\nAVAILABLE EVIDENCE:\n{ev_context}\n"
            "Return only valid JSON assessing whether AVAILABLE EVIDENCE directly supports every required fact.\n"
        )
        raw_suff, err_suff, lat_suff = _call_ollama_schema(
            llm, SUFFICIENCY_ASSESSMENT_PROMPT_v1, user_prompt_suff, suff_schema
        )
        val_suff = validate_sufficiency_assessment(raw_suff, ev_map)

        # Stage B: only if Stage A passed!
        raw_b: str | None = None
        err_b: str | None = None
        lat_b = 0.0
        if val_suff["sufficiency_passed"]:
            approved_map = {eid: ev_map[eid] for eid in val_suff["approved_evidence_ids"]}
            approved_ctx = format_evidence_context(approved_map)
            user_prompt_b = (
                f"\nQUESTION:\n{query}\n\nAVAILABLE EVIDENCE:\n{approved_ctx}\n"
                "Return only valid JSON matching the required schema.\n"
            )
            raw_b, err_b, lat_b = _call_ollama_schema(
                llm, STRUCTURED_QA_SYSTEM_PROMPT_v2, user_prompt_b, answer_schema
            )
            val_b = parse_and_validate_structured_output(raw_b, approved_map)
        else:
            val_b = {
                "json_valid": True,
                "evidence_ids_valid": True,
                "citation_rendering_valid": True,
                "semantic_support_status": "unverified_exact_quote_only",
                "abstained": True,
                "abstention_reason": val_suff["rejection_reason"],
                "rejection_reason": None,
                "parsed_claims": [],
                "rendered_answer": INSUFFICIENT_EVIDENCE_RESPONSE,
                "citations": [],
                "n_claims": 0,
                "claims_without_evidence": 0,
                "stage_b_skipped": True,
            }

        total_lat_b = round(lat_suff + lat_b, 3)
        placeholder_a = PLACEHOLDER_SNIPPET.lower() in (val_a["rendered_answer"] or "").lower()
        placeholder_b = PLACEHOLDER_SNIPPET.lower() in (val_b["rendered_answer"] or "").lower()

        records.append({
            "question_id": qid,
            "answerable": q["answerable"],
            "type": q["type"],
            "question": query,
            "retrieved_chunk_ids": [p["chunk_id"] for p in passages],
            "arm_a_phase1": {
                "raw_output": raw_a,
                "execution_error": err_a,
                "latency_seconds": lat_a,
                "placeholder_echo": placeholder_a,
                **val_a,
            },
            "arm_b_phase2": {
                "stage_a_raw_output": raw_suff,
                "stage_a_error": err_suff,
                "stage_a_latency_seconds": lat_suff,
                "stage_a": val_suff,
                "stage_b_raw_output": raw_b,
                "stage_b_error": err_b,
                "stage_b_latency_seconds": lat_b,
                "total_latency_seconds": total_lat_b,
                "placeholder_echo": placeholder_b,
                **val_b,
            },
        })

        review_rows.append({
            "question_id": qid,
            "answerable": q["answerable"],
            "question": query,
            "arm_a_rendered": val_a["rendered_answer"],
            "arm_a_abstained": val_a["abstained"],
            "arm_b_stage_a_passed": val_suff["sufficiency_passed"],
            "arm_b_approved_eids": "|".join(val_suff["approved_evidence_ids"]),
            "arm_b_rendered": val_b["rendered_answer"],
            "arm_b_abstained": val_b["abstained"],
            "arm_b_stage_a_rejection": val_suff["rejection_reason"] or "",
        })

    ans_recs = [r for r in records if r["answerable"]]
    unans_recs = [r for r in records if not r["answerable"]]

    summary = {
        "paper_id": PAPER_ID,
        "model": MODEL_NAME,
        "options": LLMService.DEFAULT_OPTIONS,
        "arm_a_prompt": STRUCTURED_QA_SYSTEM_PROMPT_VERSION,
        "arm_a_prompt_sha256": STRUCTURED_QA_PROMPT_SHA256,
        "arm_b_stage_a_prompt": SUFFICIENCY_ASSESSMENT_PROMPT_VERSION,
        "arm_b_stage_a_prompt_sha256": SUFFICIENCY_PROMPT_SHA256,
        "arm_b_stage_b_prompt": STRUCTURED_QA_SYSTEM_PROMPT_v2_VERSION,
        "arm_b_stage_b_prompt_sha256": STRUCTURED_QA_v2_PROMPT_SHA256,
        "n_questions": len(records),
        "n_answerable": len(ans_recs),
        "n_unanswerable": len(unans_recs),
        "arm_a_phase1_answerable": {
            "answered_with_valid_cites": sum(1 for r in ans_recs if r["arm_a_phase1"]["citation_rendering_valid"] and not r["arm_a_phase1"]["abstained"]),
            "abstained": sum(1 for r in ans_recs if r["arm_a_phase1"]["abstained"]),
            "placeholder_echoes": sum(1 for r in ans_recs if r["arm_a_phase1"]["placeholder_echo"]),
            "mean_latency_s": round(sum(r["arm_a_phase1"]["latency_seconds"] for r in records) / len(records), 2),
            "total_latency_s": round(sum(r["arm_a_phase1"]["latency_seconds"] for r in records), 2),
        },
        "arm_a_phase1_unanswerable": {
            "abstained": sum(1 for r in unans_recs if r["arm_a_phase1"]["abstained"]),
            "hallucinated_with_cites": sum(1 for r in unans_recs if not r["arm_a_phase1"]["abstained"] and r["arm_a_phase1"]["citation_rendering_valid"]),
        },
        "arm_b_phase2_answerable": {
            "stage_a_json_valid": sum(1 for r in ans_recs if r["arm_b_phase2"]["stage_a"]["sufficiency_json_valid"]),
            "stage_a_passed": sum(1 for r in ans_recs if r["arm_b_phase2"]["stage_a"]["sufficiency_passed"]),
            "answered_with_valid_cites": sum(1 for r in ans_recs if r["arm_b_phase2"]["citation_rendering_valid"] and not r["arm_b_phase2"]["abstained"]),
            "abstained": sum(1 for r in ans_recs if r["arm_b_phase2"]["abstained"]),
            "placeholder_echoes": sum(1 for r in ans_recs if r["arm_b_phase2"]["placeholder_echo"]),
            "claims_without_evidence": sum(r["arm_b_phase2"]["claims_without_evidence"] for r in ans_recs),
            "mean_latency_s": round(sum(r["arm_b_phase2"]["total_latency_seconds"] for r in records) / len(records), 2),
            "total_latency_s": round(sum(r["arm_b_phase2"]["total_latency_seconds"] for r in records), 2),
        },
        "arm_b_phase2_unanswerable": {
            "stage_a_json_valid": sum(1 for r in unans_recs if r["arm_b_phase2"]["stage_a"]["sufficiency_json_valid"]),
            "stage_a_passed_false_positive": sum(1 for r in unans_recs if r["arm_b_phase2"]["stage_a"]["sufficiency_passed"]),
            "correctly_abstained": sum(1 for r in unans_recs if r["arm_b_phase2"]["abstained"]),
            "hallucinated_with_cites": sum(1 for r in unans_recs if not r["arm_b_phase2"]["abstained"] and r["arm_b_phase2"]["citation_rendering_valid"]),
        },
    }

    (out_dir / "dev_phase2_results.json").write_text(
        json.dumps({"summary": summary, "questions": records}, indent=2), encoding="utf-8"
    )
    with open(out_dir / "dev_phase2_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
        w.writeheader()
        w.writerows(review_rows)

    print(f"Wrote Phase 2 dev experiment to {out_dir}")
    print(json.dumps(summary, indent=2))
    return out_dir


if __name__ == "__main__":
    run_phase2_experiment()
