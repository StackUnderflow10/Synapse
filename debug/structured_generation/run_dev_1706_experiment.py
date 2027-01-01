"""
Isolated Development Experiment on Paper 1706.03762 (Attention Is All You Need)
(debug/structured_generation/run_dev_1706_experiment.py).

Compares:
  - Arm A: Free-text V2 generation (`QA_SYSTEM_PROMPT_v3`)
  - Arm B: Structured claim-and-evidence V2 generation (`STRUCTURED_QA_SYSTEM_PROMPT_v1`)

Both arms use identical model (`qwen2.5:3b`), identical decoding options
(`LLMService.DEFAULT_OPTIONS`), identical V2 Hybrid RRF@8 contexts, and
identical evidence passages.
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

from app.generation.llm import LLMService, LLMServiceError
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from debug.run_corrected_e2e_v2_sidecar_eval import PROMPT_SHA256 as V3_PROMPT_SHA256
from debug.run_corrected_e2e_v2_sidecar_eval import QA_SYSTEM_PROMPT_v3
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2
from debug.run_qa_generation_eval import build_qa_trace_from_llm
from debug.structured_generation.prompts import (
    STRUCTURED_QA_PROMPT_SHA256,
    STRUCTURED_QA_SYSTEM_PROMPT_VERSION,
    STRUCTURED_QA_SYSTEM_PROMPT_v1,
)
from debug.structured_generation.schema import (
    StructuredAnswer,
    build_evidence_map,
    format_evidence_context,
    sanitize_evidence_text,
)
from debug.structured_generation.validator import parse_and_validate_structured_output

DEV_PDF = Path("data/papers/1706.03762.pdf")
PAPER_ID = "1706.03762"
MODEL_NAME = "qwen2.5:3b"

DEV_QUESTIONS_1706 = [
    {"id": "1706_q01", "answerable": True, "type": "architecture", "question": "How many identical layers are in the Transformer encoder and decoder stacks?"},
    {"id": "1706_q02", "answerable": True, "type": "equation", "question": "What is the scaling factor used inside Scaled Dot-Product Attention, and why is it used?"},
    {"id": "1706_q03", "answerable": True, "type": "architecture", "question": "How many parallel attention heads are used in the base Transformer model, and what is dk and dv for each head?"},
    {"id": "1706_q04", "answerable": True, "type": "training", "question": "Which optimizer and beta hyperparameters were used to train the Transformer models?"},
    {"id": "1706_q05", "answerable": True, "type": "training", "question": "How many NVIDIA P100 GPUs and how long did it take to train the base Transformer model?"},
    {"id": "1706_q06", "answerable": True, "type": "table_numeric", "question": "What BLEU score did the big Transformer model achieve on WMT 2014 English-to-German translation?"},
    {"id": "1706_q07", "answerable": True, "type": "table_numeric", "question": "What BLEU score did the big Transformer model achieve on WMT 2014 English-to-French translation?"},
    {"id": "1706_q08", "answerable": True, "type": "architecture", "question": "What functions are used for positional encodings in the Transformer?"},
    {"id": "1706_q09", "answerable": True, "type": "regularization", "question": "What dropout rate and label smoothing value were used during training of the base model?"},
    {"id": "1706_q10", "answerable": True, "type": "complexity", "question": "What is the per-layer computational complexity of self-attention compared to recurrent layers?"},
    {"id": "1706_q11", "answerable": False, "type": "unanswerable", "question": "What ImageNet Top-1 accuracy did the Transformer achieve?"},
    {"id": "1706_q12", "answerable": False, "type": "unanswerable", "question": "How does Rotary Position Embedding (RoPE) compare to absolute positional encodings in this paper?"},
    {"id": "1706_q13", "answerable": False, "type": "unanswerable", "question": "What is the parameter count and context window of Llama-3 reported in this paper?"},
    {"id": "1706_q14", "answerable": False, "type": "unanswerable", "question": "What was the carbon footprint in kg CO2eq reported for training the Transformer?"},
]


def run_dev_experiment(out_dir: Path | None = None) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = Path(f"benchmark/outputs/dev_structured_gen_1706_03762_{ts}")
    out_dir.mkdir(parents=True, exist_ok=False)

    _, v2_chunks = build_paper_chunks_v2(PAPER_ID, DEV_PDF)
    chunks_by_id = {c["chunk_id"]: c for c in v2_chunks}

    bm25 = BM25Retriever(v2_chunks, k1=1.5, b=0.75)
    dense = DenseRetriever(v2_chunks)
    hybrid = HybridRRFRetriever(v2_chunks, k_rrf=60)
    llm = LLMService(model=MODEL_NAME)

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

        # Arm A: Free-text baseline (`QA_SYSTEM_PROMPT_v3`)
        t0 = time.perf_counter()
        arm_a = build_qa_trace_from_llm(query, passages, llm, system_prompt=QA_SYSTEM_PROMPT_v3)
        lat_a = round(time.perf_counter() - t0, 3)

        # Arm B: Structured claim-and-evidence (`STRUCTURED_QA_SYSTEM_PROMPT_v1` + JSON mode)
        user_prompt_b = (
            f"\nQUESTION:\n{query}\n\nAVAILABLE EVIDENCE:\n{ev_context}\n"
            "Return only valid JSON matching the required schema.\n"
        )
        t1 = time.perf_counter()
        raw_b: str | None = None
        err_b: str | None = None
        try:
            chat_resp = llm.client.chat(
                model=llm.model,
                messages=[
                    {"role": "system", "content": STRUCTURED_QA_SYSTEM_PROMPT_v1},
                    {"role": "user", "content": user_prompt_b},
                ],
                format=StructuredAnswer.model_json_schema(),
                options=llm.options,
                keep_alive=llm.keep_alive,
                stream=False,
            )
            raw_b = chat_resp["message"]["content"].strip()
        except Exception as exc:
            err_b = str(exc)
        lat_b = round(time.perf_counter() - t1, 3)
        val_b = parse_and_validate_structured_output(raw_b, ev_map)

        records.append({
            "question_id": qid,
            "answerable": q["answerable"],
            "type": q["type"],
            "question": query,
            "retrieved_chunk_ids": [p["chunk_id"] for p in passages],
            "arm_a_free_text": {
                "generation_outcome": arm_a["generation_outcome"],
                "raw_output": arm_a["raw_model_output"],
                "post_gate_answer": arm_a["post_gate_qa_response"]["answer"],
                "citations": arm_a["post_gate_qa_response"]["citations"],
                "latency_seconds": lat_a,
                "execution_error": arm_a["execution_error"],
            },
            "arm_b_structured": {
                "raw_output": raw_b,
                "execution_error": err_b,
                "latency_seconds": lat_b,
                **val_b,
            },
        })

        ev_text_flat = sanitize_evidence_text(
            "\n---\n".join(
                f"[{eid}] (p.{info['page']} {info['section']}): {info['evidence_text']}"
                for eid, info in ev_map.items()
            )
        )
        for c in val_b["parsed_claims"]:
            review_rows.append({
                "question_id": qid,
                "answerable": q["answerable"],
                "question": query,
                "claim_id": c["claim_id"],
                "statement": c["statement"],
                "evidence_ids": "|".join(c["evidence_ids"]),
                "confidence": c["confidence"],
                "retrieved_evidence_text": ev_text_flat,
                "human_claim_supported_by_cited_evidence": "",
                "human_notes": "",
            })

    # Summary metrics
    ans_recs = [r for r in records if r["answerable"]]
    unans_recs = [r for r in records if not r["answerable"]]
    summary = {
        "paper_id": PAPER_ID,
        "model": MODEL_NAME,
        "options": LLMService.DEFAULT_OPTIONS,
        "arm_a_prompt_sha256": V3_PROMPT_SHA256,
        "arm_b_prompt_version": STRUCTURED_QA_SYSTEM_PROMPT_VERSION,
        "arm_b_prompt_sha256": STRUCTURED_QA_PROMPT_SHA256,
        "n_questions": len(records),
        "n_answerable": len(ans_recs),
        "n_unanswerable": len(unans_recs),
        "arm_a_answerable": {
            "answered_with_citations": sum(1 for r in ans_recs if r["arm_a_free_text"]["generation_outcome"] == "answered_with_citations"),
            "rejected_missing_citations": sum(1 for r in ans_recs if r["arm_a_free_text"]["generation_outcome"] == "rejected_missing_citations"),
            "model_explicitly_abstained": sum(1 for r in ans_recs if r["arm_a_free_text"]["generation_outcome"] == "model_explicitly_abstained"),
            "mean_latency_s": round(sum(r["arm_a_free_text"]["latency_seconds"] for r in records) / len(records), 2),
        },
        "arm_a_unanswerable": {
            "model_explicitly_abstained": sum(1 for r in unans_recs if r["arm_a_free_text"]["generation_outcome"] == "model_explicitly_abstained"),
            "rejected_missing_citations": sum(1 for r in unans_recs if r["arm_a_free_text"]["generation_outcome"] == "rejected_missing_citations"),
        },
        "arm_b_answerable": {
            "json_valid": sum(1 for r in ans_recs if r["arm_b_structured"]["json_valid"]),
            "evidence_ids_valid": sum(1 for r in ans_recs if r["arm_b_structured"]["evidence_ids_valid"]),
            "citation_rendering_valid": sum(1 for r in ans_recs if r["arm_b_structured"]["citation_rendering_valid"] and not r["arm_b_structured"]["abstained"]),
            "abstained": sum(1 for r in ans_recs if r["arm_b_structured"]["abstained"]),
            "total_claims": sum(r["arm_b_structured"]["n_claims"] for r in ans_recs),
            "claims_without_evidence": sum(r["arm_b_structured"]["claims_without_evidence"] for r in ans_recs),
            "mean_latency_s": round(sum(r["arm_b_structured"]["latency_seconds"] for r in records) / len(records), 2),
        },
        "arm_b_unanswerable": {
            "json_valid": sum(1 for r in unans_recs if r["arm_b_structured"]["json_valid"]),
            "explicit_abstention": sum(1 for r in unans_recs if r["arm_b_structured"]["abstained"]),
            "non_abstention_with_valid_cites": sum(1 for r in unans_recs if not r["arm_b_structured"]["abstained"] and r["arm_b_structured"]["citation_rendering_valid"]),
            "rejected": sum(1 for r in unans_recs if r["arm_b_structured"]["rejection_reason"] is not None),
        },
    }

    (out_dir / "dev_experiment_results.json").write_text(
        json.dumps({"summary": summary, "questions": records}, indent=2), encoding="utf-8"
    )
    if review_rows:
        with open(out_dir / "human_review_claims.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
            w.writeheader()
            w.writerows(review_rows)

    print(f"Wrote 1706.03762 dev experiment to {out_dir}")
    print(json.dumps(summary, indent=2))
    return out_dir


if __name__ == "__main__":
    run_dev_experiment()
