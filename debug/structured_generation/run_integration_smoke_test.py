"""
Integration Smoke Test on Paper 1706.03762 (Both Feature-Flag Modes)
(debug/structured_generation/run_integration_smoke_test.py).

Tests `ResearchQA.answer()` with:
  - Mode OFF (`SYNAPSE_STRUCTURED_QA_ENABLED=false`, default free-text path)
  - Mode ON  (`SYNAPSE_STRUCTURED_QA_ENABLED=true`, Phase 2.2 structured path)
over identical V2 Hybrid RRF@8 retrieved contexts on `1706.03762`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.generation.llm import LLMService
from app.generation.qa import ResearchQA
from app.schemas.answer import QAResponse
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2
from debug.structured_generation.run_dev_1706_experiment import (
    DEV_PDF,
    DEV_QUESTIONS_1706,
    MODEL_NAME,
    PAPER_ID,
)


class _V2HybridSmokeRetriever:
    def __init__(self, chunks_by_id: dict, bm25, dense, hybrid, k: int = 8):
        self.chunks_by_id = chunks_by_id
        self.bm25 = bm25
        self.dense = dense
        self.hybrid = hybrid
        self.k = k

    def retrieve(self, query: str, top_k: int = 5):
        ranked = self.hybrid.fuse(self.dense.rank(query), self.bm25.rank(query))[: self.k]
        out = []
        for r in ranked:
            c = self.chunks_by_id[r["chunk_id"]]
            out.append({
                "chunk_id": c["chunk_id"],
                "text": c.get("evidence_text") or c.get("text", ""),
                "metadata": {
                    "paper_id": c["paper_id"],
                    "section": c["section"],
                    "page": c["page"],
                },
            })
        return out


def run_smoke_test() -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"benchmark/outputs/integration_smoke_1706_03762_{ts}")
    out_dir.mkdir(parents=True, exist_ok=False)

    _, v2_chunks = build_paper_chunks_v2(PAPER_ID, DEV_PDF)
    chunks_by_id = {c["chunk_id"]: c for c in v2_chunks}
    retriever = _V2HybridSmokeRetriever(
        chunks_by_id,
        BM25Retriever(v2_chunks, k1=1.5, b=0.75),
        DenseRetriever(v2_chunks),
        HybridRRFRetriever(v2_chunks, k_rrf=60),
        k=8,
    )
    llm = LLMService(model=MODEL_NAME)

    qa_off = ResearchQA(retriever=retriever, llm=llm, structured_qa_enabled=False)
    qa_on = ResearchQA(retriever=retriever, llm=llm, structured_qa_enabled=True)

    rows = []
    for q in DEV_QUESTIONS_1706:
        t0 = time.perf_counter()
        res_off = qa_off.answer(q["question"])
        lat_off = round(time.perf_counter() - t0, 3)
        QAResponse.model_validate(res_off)

        t1 = time.perf_counter()
        res_on = qa_on.answer(q["question"])
        lat_on = round(time.perf_counter() - t1, 3)
        QAResponse.model_validate(res_on)

        rows.append({
            "question_id": q["id"],
            "answerable": q["answerable"],
            "question": q["question"],
            "flag_off": {"latency_s": lat_off, **res_off},
            "flag_on": {"latency_s": lat_on, **res_on},
        })

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    summary = {
        "n_questions": len(rows),
        "flag_off": {
            "answerable_answered": sum(1 for r in ans if not r["flag_off"]["insufficient_evidence"]),
            "unanswerable_abstained": sum(1 for r in unans if r["flag_off"]["insufficient_evidence"]),
            "mean_latency_s": round(sum(r["flag_off"]["latency_s"] for r in rows) / len(rows), 2),
            "total_latency_s": round(sum(r["flag_off"]["latency_s"] for r in rows), 2),
        },
        "flag_on": {
            "answerable_answered": sum(1 for r in ans if not r["flag_on"]["insufficient_evidence"]),
            "unanswerable_abstained": sum(1 for r in unans if r["flag_on"]["insufficient_evidence"]),
            "mean_latency_s": round(sum(r["flag_on"]["latency_s"] for r in rows) / len(rows), 2),
            "total_latency_s": round(sum(r["flag_on"]["latency_s"] for r in rows), 2),
        },
    }
    (out_dir / "smoke_test_results.json").write_text(
        json.dumps({"summary": summary, "questions": rows}, indent=2), encoding="utf-8"
    )
    print(f"Wrote smoke test to {out_dir}")
    print(json.dumps(summary, indent=2))
    return out_dir


if __name__ == "__main__":
    run_smoke_test()
