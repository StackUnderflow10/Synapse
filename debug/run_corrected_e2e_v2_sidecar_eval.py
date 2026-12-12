"""
Corrected End-to-End 3-Arm RAG Evaluation (debug/run_corrected_e2e_v2_sidecar_eval.py).

Implements:
  - Phase 1: Common source-level canonical gold mapping & comparable @5/@8/@10
             retrieval metrics (source-level vs generation-eligible + sensitivity bounds).
  - Phase 2: Human mapping review package (`human_mapping_review_queue.csv` + page/bbox PNGs).
  - Phase 3: Frozen citation-compliant prompt (`QA_SYSTEM_PROMPT_v3`) with SHA256.
  - Phase 4: Table-aware and equation-aware numerical relationship verification.
  - Phase 5-8: 3-arm E2E evaluation (Arm A V2-only, Arm B V2+sidecar, Arm C V2 token-budget
               matched control) on `qwen2.5:3b` with all 15 required deliverables.

Strict isolation: does NOT modify V1/V2 production code, frozen preregistration,
gold annotations, or prior benchmark outputs.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.generation.llm import LLMService
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from app.ingestion.chunker_v3 import PaperChunkerV3
from app.ingestion.chunker_v3_1 import PaperChunkerV3_1
from app.ingestion.pdf_parser_v3 import PDFParserV3
from benchmark.retrieval.metrics import parse_extracted_blocks
from benchmark.retrieval.statistics import paired_bootstrap_recall_diff
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files
from debug.build_mapping_review_package import build_mapping_review_package
from debug.canonical_gold_evaluation import (
    build_canonical_gold_mappings,
    evaluate_canonical_retrieval_at_cutoffs,
    evaluate_canonical_span_hit,
)
from debug.numerical_relationship_verifier import verify_numerical_and_structured_relationships
from debug.qa_citation_verifier import verify_qa_response
from debug.run_e2e_v2_vs_sidecar_eval import classify_semantic_output
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2
from debug.run_qa_generation_eval import _token_f1_against_expected, build_qa_trace_from_llm
from debug.run_qa_prompt_ablation import QA_SYSTEM_PROMPT_v2
from debug.structured_sidecar_retriever import (
    TOKEN_COUNTER_METHOD,
    PaperStructuredSidecarIndex,
    StructuredSidecarRetriever,
)

DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
MODEL_NAME = "qwen2.5:3b"
PROMPT_VERSION = "QA_SYSTEM_PROMPT_v3"

QA_SYSTEM_PROMPT_v3 = f"""{QA_SYSTEM_PROMPT_v2.strip()}

TABLE, EQUATION & INFERENCE PRECISION RULES:
1. Preserve the exact relationship between every numerical value and its table row (dataset, model, corpus) and column header (metric, split, count, parameter). Never assign a value from one column or row to another.
2. If a table or equation appears incomplete or ambiguous, do not guess missing cells or terms; state the limitation or abstain.
3. Explicitly distinguish statements directly made by the paper from any inference or synthesis; never present an inference as an explicit claim from the paper.
"""

PROMPT_SHA256 = hashlib.sha256(QA_SYSTEM_PROMPT_v3.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _merge_arm_b_ranking_for_cutoff(
    v2_ranking: list[dict[str, Any]],
    sidecar_ranking: list[dict[str, Any]],
    primary_k: int = 8,
    max_sidecar: int = 2,
) -> list[dict[str, Any]]:
    """
    Construct deterministic Arm B ranking at @5/@8/@10 for comparable cutoff metrics:
    interleaves up to `max_sidecar` top sidecar candidates after the top V2 prose hits,
    preserving raw rank integers 1..N without promoting ineligible chunks.
    """
    merged: list[dict[str, Any]] = []
    v2_top = v2_ranking[:primary_k]
    sc_top = sidecar_ranking[:max_sidecar]
    # Place top-4 V2, then sidecar candidates, then remaining V2 (all within @10)
    combined_cids = (
        [r["chunk_id"] for r in v2_top[:4]]
        + [r["chunk_id"] for r in sc_top]
        + [r["chunk_id"] for r in v2_top[4:]]
        + [r["chunk_id"] for r in v2_ranking[primary_k:]]
    )
    seen: set[str] = set()
    rank = 1
    for cid in combined_cids:
        if cid in seen:
            continue
        seen.add(cid)
        merged.append({"chunk_id": cid, "rank": rank})
        rank += 1
    return merged


def run_corrected_experiment(out_dir: Path | None = None) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = Path(f"benchmark/outputs/corrected_e2e_v2_sidecar_{ts}")
    out_dir.mkdir(parents=True, exist_ok=False)

    paper_paths = sorted(glob.glob("benchmark/papers/*.json"))
    val_errors, val_warnings = validate_files(paper_paths, pilot=True)
    if val_errors:
        raise RuntimeError(f"Paper validation failed: {val_errors}")

    papers_data = [json.load(open(p, encoding="utf-8")) for p in paper_paths]

    sidecar_retriever = StructuredSidecarRetriever(
        primary_k=8,
        sidecar_pool_k=6,
        max_sidecar_chunks=2,
        max_context_words=4500,
    )
    llm = LLMService(model=MODEL_NAME)

    canonical_texts: dict[str, str] = {}
    ext_blocks_by_paper: dict[str, list[dict[str, Any]]] = {}
    v2_chunks_by_paper: dict[str, list[dict[str, Any]]] = {}
    v3_chunks_by_paper: dict[str, list[dict[str, Any]]] = {}
    v3_1_chunks_by_paper: dict[str, list[dict[str, Any]]] = {}
    pdf_paths_by_paper: dict[str, Path] = {}
    indices_by_paper: dict[str, PaperStructuredSidecarIndex] = {}
    chunk_lookup: dict[str, dict[str, Any]] = {}

    for pdata in papers_data:
        pid = pdata["paper_id"]
        pdf_path = resolve_pdf_for_paper(pid, DEFAULT_PDF_DIR)
        pdf_paths_by_paper[pid] = pdf_path
        canon = read_canonical_text(f"benchmark/extracted/{pid}.txt")
        canonical_texts[pid] = canon
        ext_blocks_by_paper[pid] = parse_extracted_blocks(canon)

        _, v2_c = build_paper_chunks_v2(pid, pdf_path)
        v3_c = PaperChunkerV3().create_chunks_from_pages(
            pid, PDFParserV3().parse(pdf_path, paper_id=pid)
        )
        v3_1_c = PaperChunkerV3_1(enrich_structured_search_text=True).build_chunks(pid, pdf_path)

        v2_chunks_by_paper[pid] = v2_c
        v3_chunks_by_paper[pid] = v3_c
        v3_1_chunks_by_paper[pid] = v3_1_c
        indices_by_paper[pid] = PaperStructuredSidecarIndex(pid, v2_c, v3_1_c)

        for c in v2_c:
            chunk_lookup[c["chunk_id"]] = {**c, "layer": "v2_prose"}
        for c in v3_1_c:
            chunk_lookup[c["chunk_id"]] = c

    # Phase 1: Canonical Gold Mapping
    canonical_records = build_canonical_gold_mappings(
        papers_data,
        ext_blocks_by_paper,
        v2_chunks_by_paper,
        v3_chunks_by_paper,
        v3_1_chunks_by_paper,
    )
    spans_by_qid: dict[str, list[dict[str, Any]]] = {}
    for rec in canonical_records:
        spans_by_qid.setdefault(rec["question_id"], []).append(rec)

    all_questions: list[dict[str, Any]] = []
    questions_by_id: dict[str, dict[str, Any]] = {}
    for pdata in papers_data:
        pid = pdata["paper_id"]
        for q in pdata["questions"]:
            q_rec = {**q, "paper_id": pid}
            all_questions.append(q_rec)
            questions_by_id[q["id"]] = q_rec

    # Phase 2: Human Mapping Review Package (29 high-risk spans + PNG crops)
    mapping_review_rows = build_mapping_review_package(
        canonical_records, questions_by_id, pdf_paths_by_paper, chunk_lookup, out_dir
    )

    # Retrieval + Generation across Arm A, Arm B, Arm C
    arm_names = ("arm_a_v2_only", "arm_b_v2_sidecar", "arm_c_v2_budget_control")
    rankings_for_cutoff: dict[str, dict[str, list[dict[str, Any]]]] = {a: {} for a in arm_names}
    retrieval_per_q: list[dict[str, Any]] = []
    generation_per_q: list[dict[str, Any]] = []
    num_rel_per_q: list[dict[str, Any]] = []

    for q in all_questions:
        qid = q["id"]
        pid = q["paper_id"]
        query = q["question"]
        idx_obj = indices_by_paper[pid]

        v2_ranking = idx_obj.rank_v2(query)
        sidecar_ranking = idx_obj.rank_sidecar(query)

        res_a = sidecar_retriever.retrieve_arm_a(qid, pid, v2_ranking, idx_obj.v2_by_id)
        res_b = sidecar_retriever.retrieve_arm_b(
            qid, pid, v2_ranking, idx_obj.v2_by_id, sidecar_ranking, idx_obj.structured_by_id
        )
        res_c = sidecar_retriever.retrieve_arm_c_matched_budget(
            qid,
            pid,
            v2_ranking,
            idx_obj.v2_by_id,
            target_budget_words=res_b.total_context_words,
            target_budget_tokens=res_b.total_context_tokens,
        )

        rankings_for_cutoff["arm_a_v2_only"][qid] = v2_ranking
        rankings_for_cutoff["arm_b_v2_sidecar"][qid] = _merge_arm_b_ranking_for_cutoff(
            v2_ranking, sidecar_ranking, primary_k=8, max_sidecar=2
        )
        rankings_for_cutoff["arm_c_v2_budget_control"][qid] = v2_ranking

        arm_ret_map = {
            "arm_a_v2_only": res_a,
            "arm_b_v2_sidecar": res_b,
            "arm_c_v2_budget_control": res_c,
        }

        ret_entry: dict[str, Any] = {
            "question_id": qid,
            "paper_id": pid,
            "answerable": q["answerable"],
            "canonical_gold_span_ids": [s["span_id"] for s in spans_by_qid.get(qid, [])],
            "arms": {},
        }
        gen_entry: dict[str, Any] = {
            "question_id": qid,
            "paper_id": pid,
            "question": query,
            "type": q["type"],
            "answerable": q["answerable"],
            "expected_answer": q.get("expected_answer", ""),
            "arms": {},
        }
        num_entry: dict[str, Any] = {
            "question_id": qid,
            "paper_id": pid,
            "answerable": q["answerable"],
            "arms": {},
        }

        for arm_name in arm_names:
            r_obj = arm_ret_map[arm_name]
            selected_ids = {p["chunk_id"] for p in r_obj.selected_passages}
            # Source-level retrieved IDs include withheld sidecar candidates for Arm B
            source_retrieved_ids = set(selected_ids) | {
                w["chunk_id"] for w in r_obj.withheld_sidecar_candidates
            }

            q_spans = spans_by_qid.get(qid, [])
            covered_elig: list[str] = []
            missing_elig: list[str] = []
            covered_source: list[str] = []
            span_details: list[dict[str, Any]] = []
            for sp in q_spans:
                hit_src, reps_src = evaluate_canonical_span_hit(
                    sp, source_retrieved_ids, chunk_lookup, eligible_only=False
                )
                hit_el, reps_el = evaluate_canonical_span_hit(
                    sp, selected_ids, chunk_lookup, eligible_only=True
                )
                if hit_src:
                    covered_source.append(sp["span_id"])
                if hit_el:
                    covered_elig.append(sp["span_id"])
                else:
                    missing_elig.append(sp["span_id"])
                span_details.append({
                    "span_id": sp["span_id"],
                    "source_hit": hit_src,
                    "source_reps": reps_src,
                    "eligible_hit": hit_el,
                    "eligible_reps": reps_el,
                    "ambiguous": sp["ambiguous"],
                    "requires_visual_review": sp["requires_visual_review"],
                })

            ret_entry["arms"][arm_name] = {
                "total_context_words": r_obj.total_context_words,
                "total_context_tokens": r_obj.total_context_tokens,
                "token_counter_method": TOKEN_COUNTER_METHOD,
                "n_selected_passages": len(r_obj.selected_passages),
                "selected_chunk_ids": [p["chunk_id"] for p in r_obj.selected_passages],
                "selected_ranks": [p["rank"] for p in r_obj.selected_passages],
                "sidecar_selected_count": sum(
                    1 for p in r_obj.selected_passages if p.get("layer") == "v3_1_structured_sidecar"
                ),
                "withheld_sidecar_candidates": r_obj.withheld_sidecar_candidates,
                "candidate_audit": r_obj.candidate_audit,
                "source_spans_covered": covered_source,
                "eligible_spans_covered": covered_elig,
                "eligible_spans_missing": missing_elig,
                "selected_context_all_gold_source": int(len(covered_source) == len(q_spans)) if q_spans else None,
                "selected_context_all_gold_eligible": int(len(covered_elig) == len(q_spans)) if q_spans else None,
                "per_span": span_details,
            }

            t0 = time.perf_counter()
            trace = build_qa_trace_from_llm(
                query, r_obj.selected_passages, llm, system_prompt=QA_SYSTEM_PROMPT_v3
            )
            latency_s = round(time.perf_counter() - t0, 3)

            sem_kind = classify_semantic_output(
                trace["raw_model_output"], trace["generation_outcome"]
            )
            verif = verify_qa_response(
                trace["post_gate_qa_response"],
                trace["evidence_map"],
                canonical_texts_by_paper=canonical_texts,
            )
            num_raw = verify_numerical_and_structured_relationships(
                trace["raw_model_output"], trace["evidence_map"], chunk_lookup=chunk_lookup
            )
            num_pg = verify_numerical_and_structured_relationships(
                trace["post_gate_qa_response"]["answer"],
                trace["evidence_map"],
                chunk_lookup=chunk_lookup,
            )
            raw_f1 = (
                _token_f1_against_expected(
                    trace["raw_model_output"] or "", q.get("expected_answer", "")
                )
                if q["answerable"] and sem_kind == "substantive_answer"
                else None
            )
            pg_f1 = (
                _token_f1_against_expected(
                    trace["post_gate_qa_response"]["answer"], q.get("expected_answer", "")
                )
                if q["answerable"] and trace["generation_outcome"] == "answered_with_citations"
                else None
            )

            gen_entry["arms"][arm_name] = {
                **trace,
                "latency_seconds": latency_s,
                "context_tokens": r_obj.total_context_tokens,
                "context_words": r_obj.total_context_words,
                "semantic_output_kind": sem_kind,
                "citation_verification": verif,
                "raw_token_f1_proxy": raw_f1,
                "post_gate_token_f1_proxy": pg_f1,
            }
            num_entry["arms"][arm_name] = {
                "raw": num_raw,
                "post_gate": num_pg,
            }

        retrieval_per_q.append(ret_entry)
        generation_per_q.append(gen_entry)
        num_rel_per_q.append(num_entry)

    # Comparable @5/@8/@10 retrieval evaluation + sensitivity bounds
    retrieval_comparison: dict[str, Any] = {
        "run_metadata": {"paper_json_paths": paper_paths},
        "arms": {},
    }
    for arm_name in arm_names:
        rk = rankings_for_cutoff[arm_name]
        src_std = evaluate_canonical_retrieval_at_cutoffs(
            all_questions, spans_by_qid, rk, chunk_lookup, (5, 8, 10), eligible_only=False, ambiguity_mode="best_case"
        )
        src_worst = evaluate_canonical_retrieval_at_cutoffs(
            all_questions, spans_by_qid, rk, chunk_lookup, (5, 8, 10), eligible_only=False, ambiguity_mode="worst_case"
        )
        elig_std = evaluate_canonical_retrieval_at_cutoffs(
            all_questions, spans_by_qid, rk, chunk_lookup, (5, 8, 10), eligible_only=True, ambiguity_mode="best_case"
        )
        elig_worst = evaluate_canonical_retrieval_at_cutoffs(
            all_questions, spans_by_qid, rk, chunk_lookup, (5, 8, 10), eligible_only=True, ambiguity_mode="worst_case"
        )
        sel_src = [r["arms"][arm_name]["selected_context_all_gold_source"] for r in retrieval_per_q if r["answerable"]]
        sel_elig = [r["arms"][arm_name]["selected_context_all_gold_eligible"] for r in retrieval_per_q if r["answerable"]]
        retrieval_comparison["arms"][arm_name] = {
            "source_level_best_case": src_std["by_cutoff"],
            "source_level_worst_case": src_worst["by_cutoff"],
            "generation_eligible_best_case": elig_std["by_cutoff"],
            "generation_eligible_worst_case": elig_worst["by_cutoff"],
            "selected_context_source_all_gold": round(sum(sel_src) / len(sel_src), 4),
            "selected_context_eligible_all_gold": round(sum(sel_elig) / len(sel_elig), 4),
        }

    # Aggregate Answer, Citation, and Efficiency evaluations
    answer_eval: dict[str, Any] = {"summary": {"experiment_type": "qa_generation_exploratory"}, "arms": {}}
    citation_eval: dict[str, Any] = {"summary": {"experiment_type": "qa_generation_exploratory"}, "arms": {}}

    for arm_name in arm_names:
        ans_items = [g for g in generation_per_q if g["answerable"]]
        unans_items = [g for g in generation_per_q if not g["answerable"]]

        def _count(items: list[dict[str, Any]], key: str) -> dict[str, int]:
            c: dict[str, int] = {}
            for it in items:
                v = it["arms"][arm_name][key]
                c[v] = c.get(v, 0) + 1
            return c

        raw_f1s = [it["arms"][arm_name]["raw_token_f1_proxy"] for it in ans_items if it["arms"][arm_name]["raw_token_f1_proxy"] is not None]
        pg_f1s = [it["arms"][arm_name]["post_gate_token_f1_proxy"] for it in ans_items if it["arms"][arm_name]["post_gate_token_f1_proxy"] is not None]
        all_q_pg_f1s = [it["arms"][arm_name]["post_gate_token_f1_proxy"] or 0.0 for it in ans_items]
        latencies = [it["arms"][arm_name]["latency_seconds"] for it in generation_per_q]
        toks = [r["arms"][arm_name]["total_context_tokens"] for r in retrieval_per_q]
        passages_n = [r["arms"][arm_name]["n_selected_passages"] for r in retrieval_per_q]
        sc_sel = sum(r["arms"][arm_name]["sidecar_selected_count"] for r in retrieval_per_q)
        sc_wh = sum(len(r["arms"][arm_name]["withheld_sidecar_candidates"]) for r in retrieval_per_q)

        answer_eval["arms"][arm_name] = {
            "answerable_total": len(ans_items),
            "answerable_outcomes": _count(ans_items, "generation_outcome"),
            "answerable_semantic_kinds": _count(ans_items, "semantic_output_kind"),
            "answerable_mean_token_f1_all_50_post_gate": round(sum(all_q_pg_f1s) / len(all_q_pg_f1s), 4),
            "answerable_mean_token_f1_substantive_raw": round(sum(raw_f1s) / len(raw_f1s), 4) if raw_f1s else 0.0,
            "answerable_mean_token_f1_gate_passed": round(sum(pg_f1s) / len(pg_f1s), 4) if pg_f1s else 0.0,
            "unanswerable_total": len(unans_items),
            "unanswerable_outcomes": _count(unans_items, "generation_outcome"),
            "unanswerable_semantic_kinds": _count(unans_items, "semantic_output_kind"),
            "efficiency": {
                "mean_context_tokens": round(sum(toks) / len(toks), 1),
                "mean_passages": round(sum(passages_n) / len(passages_n), 2),
                "sidecar_selected_total": sc_sel,
                "sidecar_withheld_total": sc_wh,
                "mean_latency_seconds": round(sum(latencies) / len(latencies), 2),
            },
        }

        cit_s = {
            "total_claims_verified": 0,
            "structurally_supported_claims": 0,
            "heuristic_supported_claims": 0,
            "missing_citation_claims": 0,
            "invalid_eid_claims": 0,
            "not_applicable_abstentions": 0,
            "answers_with_fabricated_quotes": 0,
            "raw_num_checked": 0,
            "raw_num_relationship_validated": 0,
            "raw_num_relationship_mismatches": 0,
            "raw_num_not_found": 0,
            "post_gate_num_relationship_mismatches": 0,
            "post_gate_num_not_found": 0,
        }
        for it, nm in zip(generation_per_q, num_rel_per_q):
            v = it["arms"][arm_name]["citation_verification"]
            if v.get("verification_status") == "not_applicable":
                cit_s["not_applicable_abstentions"] += 1
            else:
                cit_s["total_claims_verified"] += v.get("n_claims", 0)
                cit_s["structurally_supported_claims"] += v.get("n_structurally_supported_claims", 0)
                cit_s["heuristic_supported_claims"] += v.get("n_supported_claims", 0)
                cit_s["missing_citation_claims"] += v.get("n_missing_citation_claims", 0)
                cit_s["invalid_eid_claims"] += v.get("n_invalid_eid_claims", 0)
                if v.get("n_fabricated_quotes", 0) > 0:
                    cit_s["answers_with_fabricated_quotes"] += 1
            nr = nm["arms"][arm_name]["raw"]
            np_ = nm["arms"][arm_name]["post_gate"]
            cit_s["raw_num_checked"] += nr.get("n_numbers_checked", 0)
            cit_s["raw_num_relationship_validated"] += nr.get("n_relationship_validated", 0)
            cit_s["raw_num_relationship_mismatches"] += nr.get("n_relationship_mismatches", 0)
            cit_s["raw_num_not_found"] += nr.get("n_numbers_not_found", 0)
            cit_s["post_gate_num_relationship_mismatches"] += np_.get("n_relationship_mismatches", 0)
            cit_s["post_gate_num_not_found"] += np_.get("n_numbers_not_found", 0)
        citation_eval["arms"][arm_name] = cit_s

    # Paired Bootstrap Comparisons (1000 resamples, seed=42)
    def _v_src_ret(arm: str) -> list[int]:
        return [int(r["arms"][arm]["selected_context_all_gold_source"] or 0) for r in retrieval_per_q if r["answerable"]]

    def _v_elig_ret(arm: str) -> list[int]:
        return [int(r["arms"][arm]["selected_context_all_gold_eligible"] or 0) for r in retrieval_per_q if r["answerable"]]

    def _v_gate(arm: str) -> list[int]:
        return [1 if g["arms"][arm]["generation_outcome"] == "answered_with_citations" else 0 for g in generation_per_q if g["answerable"]]

    def _v_abst(arm: str) -> list[int]:
        return [1 if g["arms"][arm]["semantic_output_kind"] == "clean_explicit_abstention" else 0 for g in generation_per_q if not g["answerable"]]

    paired = {
        "n_resamples": 1000,
        "seed": 42,
        "comparisons": {
            "arm_b_vs_arm_a_source_retrieval": paired_bootstrap_recall_diff(_v_src_ret("arm_b_v2_sidecar"), _v_src_ret("arm_a_v2_only"), 1000, 42),
            "arm_b_vs_arm_a_eligible_retrieval": paired_bootstrap_recall_diff(_v_elig_ret("arm_b_v2_sidecar"), _v_elig_ret("arm_a_v2_only"), 1000, 42),
            "arm_b_vs_arm_a_answerable_gate_passed": paired_bootstrap_recall_diff(_v_gate("arm_b_v2_sidecar"), _v_gate("arm_a_v2_only"), 1000, 42),
            "arm_c_vs_arm_a_answerable_gate_passed": paired_bootstrap_recall_diff(_v_gate("arm_c_v2_budget_control"), _v_gate("arm_a_v2_only"), 1000, 42),
            "arm_b_vs_arm_c_answerable_gate_passed": paired_bootstrap_recall_diff(_v_gate("arm_b_v2_sidecar"), _v_gate("arm_c_v2_budget_control"), 1000, 42),
            "arm_b_vs_arm_a_unanswerable_clean_abstention": paired_bootstrap_recall_diff(_v_abst("arm_b_v2_sidecar"), _v_abst("arm_a_v2_only"), 1000, 42),
        },
    }

    # Write all JSON / CSV deliverables
    canonical_summary = {
        "total_gold_spans": len(canonical_records),
        "ambiguous_spans": sum(1 for r in canonical_records if r["ambiguous"]),
        "requires_visual_review_spans": sum(1 for r in canonical_records if r["requires_visual_review"]),
        "high_risk_mapping_review_count": len(mapping_review_rows),
        "spans": canonical_records,
    }
    (out_dir / "canonical_gold_mapping.json").write_text(json.dumps(canonical_summary, indent=2), encoding="utf-8")
    with open(out_dir / "canonical_gold_mapping.csv", "w", newline="", encoding="utf-8") as f:
        csv_fields = [k for k in canonical_records[0].keys()]
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in canonical_records:
            row = {k: ("|".join(v) if isinstance(v, list) else v) for k, v in r.items()}
            w.writerow(row)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model": MODEL_NAME,
        "generation_options": LLMService.DEFAULT_OPTIONS,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "system_prompt": QA_SYSTEM_PROMPT_v3,
        "token_counter_method": TOKEN_COUNTER_METHOD,
        "token_counter_disclosure": "Qwen/Qwen2.5-3B-Instruct HF tokenizer and tiktoken were unavailable offline; deterministic subword-unit proxy used for Arm B/C formatted-context budget matching.",
        "paper_ids": [p["paper_id"] for p in papers_data],
        "paper_json_paths": paper_paths,
        "no_gold_exposed_to_prompts": True,
    }
    (out_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "retrieval_comparison.json").write_text(json.dumps(retrieval_comparison, indent=2), encoding="utf-8")
    (out_dir / "retrieval_per_question.json").write_text(json.dumps({"questions": retrieval_per_q}, indent=2), encoding="utf-8")
    (out_dir / "generation_results.json").write_text(
        json.dumps({"summary": {"experiment_type": "qa_generation_exploratory"}, "questions": generation_per_q}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "answer_evaluation.json").write_text(json.dumps(answer_eval, indent=2), encoding="utf-8")
    (out_dir / "citation_evaluation.json").write_text(json.dumps(citation_eval, indent=2), encoding="utf-8")
    (out_dir / "numerical_relationship_audit.json").write_text(json.dumps({"questions": num_rel_per_q}, indent=2), encoding="utf-8")
    (out_dir / "paired_comparisons.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    # Human answer review queue CSV (all 60 Qs x 3 arms = 180 records, prioritized)
    def _ans_priority(g: dict[str, Any]) -> tuple[int, str]:
        if not g["answerable"]:
            return (0, g["question_id"])
        if g["type"] in ("table_specific", "equation", "numeric_fact", "figure_specific"):
            return (1, g["question_id"])
        return (2, g["question_id"])

    ans_rows: list[dict[str, Any]] = []
    for g in sorted(generation_per_q, key=_ans_priority):
        for arm_name in arm_names:
            ad = g["arms"][arm_name]
            ev_text = "\n---\n".join(
                f"[{eid}] ({info['paper_id']} p.{info['page']} {info['section']}): {info['evidence_text']}"
                for eid, info in ad["evidence_map"].items()
            )
            ans_rows.append({
                "question_id": g["question_id"],
                "paper_id": g["paper_id"],
                "answerable": g["answerable"],
                "question_type": g["type"],
                "arm": arm_name,
                "question": g["question"],
                "expected_answer": g["expected_answer"],
                "generation_outcome": ad["generation_outcome"],
                "semantic_output_kind": ad["semantic_output_kind"],
                "context_tokens": ad["context_tokens"],
                "raw_model_output": ad["raw_model_output"] or "",
                "post_gate_answer": ad["post_gate_qa_response"]["answer"],
                "retrieved_evidence_text": ev_text,
                "human_semantically_correct": "",
                "human_fully_supported_by_cited_evidence": "",
                "human_correct_citation": "",
                "human_correct_page": "",
                "human_numerical_claims_correct": "",
                "human_table_relationships_correct": "",
                "human_unsupported_or_fabricated_claims": "",
                "human_correct_abstention": "",
                "human_reviewer_notes": "",
            })
    with open(out_dir / "human_answer_review_queue.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ans_rows[0].keys()))
        w.writeheader()
        w.writerows(ans_rows)

    print(f"Wrote corrected E2E outputs to {out_dir}")
    print("RETRIEVAL:", json.dumps(retrieval_comparison["arms"], indent=2))
    print("ANSWER_EVAL:", json.dumps(answer_eval, indent=2))
    print("CITATION_EVAL:", json.dumps(citation_eval, indent=2))
    return out_dir


if __name__ == "__main__":
    run_corrected_experiment()
