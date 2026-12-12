"""
Read-only failure analysis for live Qwen 2.5 3B QA evaluation:
  benchmark/outputs/qa_generation_exploratory_live_20261209/qa_eval_results.json
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from benchmark.run_gate1 import resolve_pdf_for_paper
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2

LIVE_RESULTS = Path("benchmark/outputs/qa_generation_exploratory_live_20261209/qa_eval_results.json")
V2_RESULTS = Path("benchmark/outputs/exploratory_paper_scoped_v2/gate1_v2_results.json")
PDF_DIR = Path("debug/paper_preflight/pdfs")


def _classify_generation_outcome(row: dict) -> str:
    if row.get("execution_error") is not None:
        return "execution_error"
    qa = row["qa_response"]
    if not qa["insufficient_evidence"]:
        return "answered_with_citations"
    errs = qa.get("citation_errors") or []
    if any("did not reference any evidence" in e for e in errs):
        return "rejected_missing_citations"
    if any("Unknown evidence reference" in e for e in errs):
        return "rejected_invalid_evidence_ids"
    if qa["answer"].strip() == INSUFFICIENT_EVIDENCE_RESPONSE and not errs:
        return "model_explicitly_abstained"
    return "other_insufficient"


def _retrieval_sufficiency(row: dict, v2_mapping: dict) -> dict:
    if not row["answerable"]:
        return {
            "status": "not_applicable_unanswerable",
            "n_spans": 0,
            "n_spans_covered": 0,
            "span_coverage_ratio": None,
            "span_details": [],
        }
    top_k_set = set(row["retrieved_chunk_ids"])
    spans = v2_mapping["mapped_spans"]
    n_spans = len(spans)
    covered = 0
    span_details = []
    for sp in spans:
        cids = sp["matched_chunk_ids"]
        if sp.get("requires_all_chunks"):
            hit = bool(cids) and all(c in top_k_set for c in cids)
        else:
            hit = any(c in top_k_set for c in cids)
        if hit:
            covered += 1
        span_details.append({
            "gold_role": sp.get("gold_role"),
            "candidate_chunk_ids": cids,
            "requires_all_chunks": bool(sp.get("requires_all_chunks", False)),
            "covered_in_top_8": hit,
        })

    if n_spans == 0:
        status = "no_spans"
    elif covered == n_spans:
        status = "complete"
    elif covered > 0:
        status = "partial"
    else:
        status = "none"

    return {
        "status": status,
        "n_spans": n_spans,
        "n_spans_covered": covered,
        "span_coverage_ratio": round(covered / n_spans, 4) if n_spans else 0.0,
        "span_details": span_details,
    }


def _classify_verifier_failure_reasons(reasons: list[str]) -> tuple[list[str], list[str]]:
    structural = []
    heuristic = []
    for r in reasons:
        if r.startswith("low_evidence_overlap:"):
            heuristic.append(r)
        else:
            structural.append(r)
    return structural, heuristic


def analyze() -> dict:
    live = json.loads(LIVE_RESULTS.read_text(encoding="utf-8"))
    v2 = json.loads(V2_RESULTS.read_text(encoding="utf-8"))
    v2_maps = {m["id"]: m for m in v2["gold_chunk_mappings"]}

    # Load chunk texts for inspecting the 4 answered + 1 false answer
    chunks_by_id = {}
    for jp in sorted(glob.glob("benchmark/papers/*.json")):
        pid = json.loads(Path(jp).read_text(encoding="utf-8"))["paper_id"]
        _, pchunks = build_paper_chunks_v2(pid, resolve_pdf_for_paper(pid, PDF_DIR))
        for c in pchunks:
            chunks_by_id[c["chunk_id"]] = c

    per_q = live["per_question"]
    analyzed_rows = []
    answered_inspections = []

    by_paper = defaultdict(Counter)
    by_type = defaultdict(Counter)
    by_answerable = defaultdict(Counter)
    by_ret_suff = defaultdict(Counter)
    by_gen_outcome = Counter()
    by_ver_outcome = Counter()
    complete_ret_but_abstained = []

    for row in per_q:
        qid = row["id"]
        ret_suff = _retrieval_sufficiency(row, v2_maps[qid])
        gen_out = _classify_generation_outcome(row)
        cv = row["citation_verification"]

        if gen_out != "answered_with_citations":
            ver_out = "abstained_or_rejected"
        elif cv["all_claims_supported"]:
            ver_out = "all_claims_verified"
        else:
            ver_out = "has_unsupported_claims"

        by_gen_outcome[gen_out] += 1
        by_ver_outcome[ver_out] += 1
        ans_key = "answerable" if row["answerable"] else "unanswerable"
        by_answerable[ans_key][gen_out] += 1
        by_paper[row["paper_id"]][f"{ans_key}:{gen_out}"] += 1
        by_type[row["type"]][gen_out] += 1
        if row["answerable"]:
            by_ret_suff[ret_suff["status"]][gen_out] += 1
            if ret_suff["status"] == "complete" and gen_out != "answered_with_citations":
                complete_ret_but_abstained.append({
                    "id": qid,
                    "paper_id": row["paper_id"],
                    "type": row["type"],
                    "gen_outcome": gen_out,
                    "question": row["question"],
                })

        analyzed_rows.append({
            "id": qid,
            "paper_id": row["paper_id"],
            "type": row["type"],
            "answerable": row["answerable"],
            "retrieval_sufficiency": ret_suff,
            "generation_outcome": gen_out,
            "citation_verification_outcome": ver_out,
        })

        if gen_out == "answered_with_citations":
            ev_by_eid = {}
            for idx, cid in enumerate(row["retrieved_chunk_ids"], start=1):
                ev_by_eid[f"E{idx}"] = chunks_by_id[cid]
            claims_detail = []
            for cl in cv["claims"]:
                struct_r, heur_r = _classify_verifier_failure_reasons(cl["failure_reasons"])
                cited_texts = {
                    eid: {
                        "chunk_id": ev_by_eid[eid]["chunk_id"],
                        "paper_id": ev_by_eid[eid]["paper_id"],
                        "section": ev_by_eid[eid]["section"],
                        "page": ev_by_eid[eid]["page"],
                        "evidence_text": ev_by_eid[eid]["evidence_text"],
                    }
                    for eid in cl["cited_evidence_ids"]
                    if eid in ev_by_eid
                }
                claims_detail.append({
                    "claim_index": cl["claim_index"],
                    "claim": cl["claim"],
                    "cited_evidence_ids": cl["cited_evidence_ids"],
                    "supported": cl["supported"],
                    "structural_failures": struct_r,
                    "heuristic_failures": heur_r,
                    "cited_passages": cited_texts,
                })
            answered_inspections.append({
                "id": qid,
                "paper_id": row["paper_id"],
                "type": row["type"],
                "answerable": row["answerable"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "generated_answer": row["qa_response"]["answer"],
                "citations": row["qa_response"]["citations"],
                "retrieval_sufficiency": ret_suff["status"],
                "n_claims": cv["n_claims"],
                "n_supported_claims": cv["n_supported_claims"],
                "n_unsupported_claims": cv["n_unsupported_claims"],
                "n_fabricated_quotes": cv["n_fabricated_quotes"],
                "n_metadata_errors": cv["n_metadata_errors"],
                "claims_detail": claims_detail,
            })

    return {
        "live_summary": live["summary"],
        "breakdowns": {
            "generation_outcome": dict(by_gen_outcome),
            "citation_verification_outcome": dict(by_ver_outcome),
            "by_answerable": {k: dict(v) for k, v in by_answerable.items()},
            "by_retrieval_sufficiency_answerable": {k: dict(v) for k, v in by_ret_suff.items()},
            "by_paper": {k: dict(v) for k, v in sorted(by_paper.items())},
            "by_type": {k: dict(v) for k, v in sorted(by_type.items())},
        },
        "complete_retrieval_but_not_answered_count": len(complete_ret_but_abstained),
        "complete_retrieval_but_not_answered_ids": [x["id"] for x in complete_ret_but_abstained],
        "answered_inspections": answered_inspections,
        "per_question": analyzed_rows,
    }


if __name__ == "__main__":
    res = analyze()
    print("GENERATION OUTCOMES:", res["breakdowns"]["generation_outcome"])
    print("BY ANSWERABLE:", res["breakdowns"]["by_answerable"])
    print("BY RETRIEVAL SUFFICIENCY (ANSWERABLE):", res["breakdowns"]["by_retrieval_sufficiency_answerable"])
    print("BY PAPER:", res["breakdowns"]["by_paper"])
    print("BY TYPE:", res["breakdowns"]["by_type"])
    print("COMPLETE RET BUT NOT ANSWERED:", res["complete_retrieval_but_not_answered_count"])
    for ins in res["answered_inspections"]:
        print("=" * 80)
        print(ins["id"], f"(answerable={ins['answerable']}, ret={ins['retrieval_sufficiency']}, type={ins['type']})")
        print("  Q:", ins["question"])
        print("  A:", ins["generated_answer"])
        for cl in ins["claims_detail"]:
            print(f"  Claim {cl['claim_index']} (supported={cl['supported']}): {cl['claim']}")
            print(f"    structural={cl['structural_failures']} | heuristic={cl['heuristic_failures']}")
