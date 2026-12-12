"""
Isolated End-to-End RAG Evaluation: V2 Baseline vs. V3.1-Enriched Structured Sidecar
vs. V2 Expanded-Context Control (debug/run_e2e_v2_vs_sidecar_eval.py).

Strict isolation:
  - Does NOT modify V1/V2 production modules, frozen preregistration, annotations,
    or any previous benchmark output directory.
  - Writes exclusively to a new timestamped directory:
      benchmark/outputs/e2e_v2_vs_structured_sidecar_<YYYYMMDD_HHMMSS>/
  - Never exposes `search_text` or `requires_visual_review` chunks to LLM generation.
  - Never exposes gold answers or gold annotations to retrieval or generation prompts.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.generation.llm import LLMService
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT
from app.ingestion.chunker_v3 import PaperChunkerV3
from app.ingestion.chunker_v3_1 import PaperChunkerV3_1
from app.ingestion.pdf_parser_v3 import PDFParserV3
from benchmark.retrieval.metrics import parse_extracted_blocks
from benchmark.retrieval.statistics import paired_bootstrap_recall_diff
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files
from debug.qa_citation_verifier import (
    DOC_REF_RE,
    EVIDENCE_REF_RE,
    NUMBER_TOKEN_RE,
    verify_qa_response,
)
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2, map_gold_span_to_v2_chunks
from debug.run_paper_scoped_v3_1_ablation import map_gold_span_strict, map_v3_1_gold_span
from debug.run_qa_generation_eval import _token_f1_against_expected, build_qa_trace_from_llm
from debug.structured_sidecar_retriever import (
    PaperStructuredSidecarIndex,
    StructuredSidecarRetriever,
)

DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
PROMPT_VERSION = "QA_SYSTEM_PROMPT_v1"
MODEL_NAME = "qwen2.5:3b"


def classify_semantic_output(raw_output: str | None, generation_outcome: str) -> str:
    """Conservative audit-level classification of raw model output intent."""
    if generation_outcome == "execution_error" or raw_output is None:
        return "execution_error"
    stripped = raw_output.strip()
    if stripped == INSUFFICIENT_EVIDENCE_RESPONSE:
        return "clean_explicit_abstention"
    if stripped.startswith(INSUFFICIENT_EVIDENCE_RESPONSE):
        tail = stripped[len(INSUFFICIENT_EVIDENCE_RESPONSE):].strip()
        tail_no_refs = EVIDENCE_REF_RE.sub("", tail)
        if not re.sub(r"[\s.,;:()\[\]]+", "", tail_no_refs):
            return "abstention_with_trailing_citations"
    return "substantive_answer"


def audit_numerical_claims(
    raw_output: str | None,
    post_gate_answer: str,
    evidence_map: dict[str, dict[str, Any]],
    canonical_text: str,
) -> dict[str, Any]:
    """Audit numerical tokens in raw and post-gate answers against supplied evidence_text."""
    all_ev_text = "\n".join(v.get("evidence_text", "") for v in evidence_map.values())
    ev_nums = set(NUMBER_TOKEN_RE.findall(all_ev_text))
    canon_nums = set(NUMBER_TOKEN_RE.findall(canonical_text))

    def _scan(text: str | None) -> dict[str, Any]:
        if not text:
            return {"numbers_found": [], "supported_in_evidence": [], "canonical_only": [], "unsupported": []}
        cleaned = DOC_REF_RE.sub(" ", EVIDENCE_REF_RE.sub(" ", text))
        found: list[str] = []
        supported: list[str] = []
        canon_only: list[str] = []
        unsupported: list[str] = []
        for num in NUMBER_TOKEN_RE.findall(cleaned):
            found.append(num)
            if num in ev_nums:
                supported.append(num)
            elif num in canon_nums:
                canon_only.append(num)
            else:
                unsupported.append(num)
        return {
            "numbers_found": found,
            "supported_in_evidence": supported,
            "canonical_only": canon_only,
            "unsupported": unsupported,
        }

    return {
        "raw": _scan(raw_output),
        "post_gate": _scan(post_gate_answer),
    }


def _span_hit(mapped_span: dict[str, Any], retrieved_chunk_ids: set[str]) -> bool:
    cids = set(mapped_span.get("matched_chunk_ids", []))
    if not cids:
        return False
    if mapped_span.get("requires_all_chunks"):
        req = set(mapped_span.get("required_chunk_ids") or cids)
        return req.issubset(retrieved_chunk_ids)
    return bool(cids & retrieved_chunk_ids)


def _eval_retrieval_coverage(
    question: dict[str, Any],
    mapped_spans: list[dict[str, Any]],
    selected_passages: list[dict[str, Any]],
    v2_to_v3_1_prose: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not question["answerable"] or not mapped_spans:
        return {"all_gold_hit": None, "span_recall": None, "n_spans": 0, "n_hits": 0}
    ret_cids = {p["chunk_id"] for p in selected_passages}
    if v2_to_v3_1_prose:
        for p in selected_passages:
            mapped_prose_id = v2_to_v3_1_prose.get(p["chunk_id"])
            if mapped_prose_id:
                ret_cids.add(mapped_prose_id)
    hits = [1 if _span_hit(ms, ret_cids) else 0 for ms in mapped_spans]
    return {
        "all_gold_hit": int(all(hits)),
        "span_recall": round(sum(hits) / len(hits), 4),
        "n_spans": len(hits),
        "n_hits": sum(hits),
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def run_experiment(out_dir: Path | None = None) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = Path(f"benchmark/outputs/e2e_v2_vs_structured_sidecar_{ts}")
    out_dir.mkdir(parents=True, exist_ok=False)

    paper_paths = sorted(glob.glob("benchmark/papers/*.json"))
    val_errors, val_warnings = validate_files(paper_paths, pilot=True)
    if val_errors:
        raise RuntimeError(f"Benchmark validation failed: {val_errors}")

    papers_data: list[dict[str, Any]] = []
    for p_path in paper_paths:
        with open(p_path, encoding="utf-8") as f:
            papers_data.append(json.load(f))

    # Build per-paper V2, V3 (for strict gold mapping), V3.1-Enriched, and SidecarIndex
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
    indices_by_paper: dict[str, PaperStructuredSidecarIndex] = {}

    for pdata in papers_data:
        pid = pdata["paper_id"]
        pdf_path = resolve_pdf_for_paper(pid, DEFAULT_PDF_DIR)
        canon = read_canonical_text(f"benchmark/extracted/{pid}.txt")
        canonical_texts[pid] = canon
        ext_blocks_by_paper[pid] = parse_extracted_blocks(canon)

        _, v2_c = build_paper_chunks_v2(pid, pdf_path)
        v3_pages = PDFParserV3().parse(pdf_path, paper_id=pid)
        v3_c = PaperChunkerV3().create_chunks_from_pages(pid, v3_pages)
        v3_1_c = PaperChunkerV3_1(enrich_structured_search_text=True).build_chunks(pid, pdf_path)

        v2_chunks_by_paper[pid] = v2_c
        v3_chunks_by_paper[pid] = v3_c
        v3_1_chunks_by_paper[pid] = v3_1_c
        indices_by_paper[pid] = PaperStructuredSidecarIndex(pid, v2_c, v3_1_c)

    # Phase 1 mapping audit across all 134 gold spans
    mapping_records: list[dict[str, Any]] = []
    v2_spans_by_qid: dict[str, list[dict[str, Any]]] = {}
    v3_1_spans_by_qid: dict[str, list[dict[str, Any]]] = {}
    all_questions: list[dict[str, Any]] = []

    for pdata in papers_data:
        pid = pdata["paper_id"]
        ext_blocks = ext_blocks_by_paper[pid]
        v2_c = v2_chunks_by_paper[pid]
        v3_c = v3_chunks_by_paper[pid]
        v3_1_c = v3_1_chunks_by_paper[pid]

        for q in pdata["questions"]:
            qid = q["id"]
            q_rec = {**q, "paper_id": pid}
            all_questions.append(q_rec)
            v2_list: list[dict[str, Any]] = []
            v3_1_list: list[dict[str, Any]] = []
            if q["answerable"]:
                for role in ("gold_direct", "gold_supporting"):
                    for idx, span in enumerate(q.get(role, [])):
                        v2_m = map_gold_span_to_v2_chunks(pid, span, ext_blocks, v2_c)
                        v3_m = map_gold_span_strict(
                            pid, span, ext_blocks, v3_c, question_text=q["question"]
                        )
                        v3_1_m = map_v3_1_gold_span(
                            pid, span, ext_blocks, v3_1_c, v3_m, v2_m
                        )
                        v2_list.append(v2_m)
                        v3_1_list.append(v3_1_m)

                        prov = v3_1_m.get("source_provenance", [])
                        req_rev = any(p.get("requires_visual_review") for p in prov)
                        is_high_risk = (
                            v3_1_m.get("ambiguous")
                            or v3_1_m.get("mapping_method", "").endswith(":unmapped")
                            or req_rev
                            or ("table_grid_page_match" in v3_1_m.get("mapping_method", ""))
                            or ("equation_number_page_match" in v3_1_m.get("mapping_method", ""))
                            or ("figure_caption_page_match" in v3_1_m.get("mapping_method", ""))
                            or ("cross_element" in v3_1_m.get("mapping_method", ""))
                        )
                        mapping_records.append({
                            "span_id": f"{qid}:{role}:{idx}",
                            "question_id": qid,
                            "paper_id": pid,
                            "question_type": q["type"],
                            "gold_role": role,
                            "evidence_type": v3_1_m.get("evidence_type"),
                            "page": v3_1_m.get("page"),
                            "v2_matched_chunk_ids": v2_m.get("matched_chunk_ids", []),
                            "v2_match_type": v2_m.get("match_type"),
                            "v3_1_matched_chunk_ids": v3_1_m.get("matched_chunk_ids", []),
                            "v3_1_mapping_method": v3_1_m.get("mapping_method"),
                            "requires_all_chunks": bool(v3_1_m.get("requires_all_chunks")),
                            "ambiguous": bool(v3_1_m.get("ambiguous")),
                            "requires_visual_review": req_rev,
                            "high_risk_review": is_high_risk,
                            "quote_preview": span["quote"][:140],
                        })
            v2_spans_by_qid[qid] = v2_list
            v3_1_spans_by_qid[qid] = v3_1_list

    assert len(all_questions) == 60, f"Expected 60 questions, got {len(all_questions)}"

    # Run Retrieval + Generation across Arm A, Arm B, Arm C
    arm_names = ("arm_a_v2_only", "arm_b_v2_sidecar", "arm_c_v2_budget_control")
    retrieval_per_q: list[dict[str, Any]] = []
    generation_per_q: list[dict[str, Any]] = []
    numerical_per_q: list[dict[str, Any]] = []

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
            qid, pid, v2_ranking, idx_obj.v2_by_id, res_b.total_context_words
        )

        arm_ret_map = {
            "arm_a_v2_only": res_a,
            "arm_b_v2_sidecar": res_b,
            "arm_c_v2_budget_control": res_c,
        }

        ret_entry: dict[str, Any] = {"question_id": qid, "paper_id": pid, "answerable": q["answerable"], "arms": {}}
        gen_entry: dict[str, Any] = {"question_id": qid, "paper_id": pid, "question": query, "type": q["type"], "answerable": q["answerable"], "expected_answer": q.get("expected_answer", ""), "arms": {}}
        num_entry: dict[str, Any] = {"question_id": qid, "paper_id": pid, "answerable": q["answerable"], "arms": {}}
        v2_to_v3_1_prose = {
            c["v2_chunk_id"]: c["chunk_id"]
            for c in v3_1_chunks_by_paper[pid]
            if c.get("layer") == "prose" and c.get("v2_chunk_id")
        }

        for arm_name in arm_names:
            r_obj = arm_ret_map[arm_name]
            mapped_for_arm = v3_1_spans_by_qid[qid] if arm_name == "arm_b_v2_sidecar" else v2_spans_by_qid[qid]
            cov = _eval_retrieval_coverage(
                q,
                mapped_for_arm,
                r_obj.selected_passages,
                v2_to_v3_1_prose=v2_to_v3_1_prose if arm_name == "arm_b_v2_sidecar" else None,
            )

            ret_entry["arms"][arm_name] = {
                "total_context_words": r_obj.total_context_words,
                "v2_context_words": r_obj.v2_context_words,
                "sidecar_context_words": r_obj.sidecar_context_words,
                "n_selected_passages": len(r_obj.selected_passages),
                "selected_chunk_ids": [p["chunk_id"] for p in r_obj.selected_passages],
                "withheld_sidecar_candidates": r_obj.withheld_sidecar_candidates,
                "candidate_audit": r_obj.candidate_audit,
                "retrieval_coverage": cov,
            }

            trace = build_qa_trace_from_llm(query, r_obj.selected_passages, llm, system_prompt=QA_SYSTEM_PROMPT)
            sem_kind = classify_semantic_output(trace["raw_model_output"], trace["generation_outcome"])
            verif = verify_qa_response(
                trace["post_gate_qa_response"],
                trace["evidence_map"],
                canonical_texts_by_paper=canonical_texts,
            )
            f1 = (
                _token_f1_against_expected(
                    trace["post_gate_qa_response"]["answer"], q.get("expected_answer", "")
                )
                if q["answerable"] and trace["generation_outcome"] == "answered_with_citations"
                else None
            )
            gen_entry["arms"][arm_name] = {
                **trace,
                "semantic_output_kind": sem_kind,
                "citation_verification": verif,
                "token_f1_proxy": f1,
            }
            num_entry["arms"][arm_name] = audit_numerical_claims(
                trace["raw_model_output"],
                trace["post_gate_qa_response"]["answer"],
                trace["evidence_map"],
                canonical_texts[pid],
            )

        retrieval_per_q.append(ret_entry)
        generation_per_q.append(gen_entry)
        numerical_per_q.append(num_entry)

    # Aggregate Answer, Citation, Numerical & Paired Bootstrap Metrics
    answer_eval: dict[str, Any] = {"summary": {"experiment_type": "qa_generation_exploratory"}, "arms": {}}
    citation_eval: dict[str, Any] = {"summary": {"experiment_type": "qa_generation_exploratory"}, "arms": {}}

    for arm_name in arm_names:
        ans_items = [g for g in generation_per_q if g["answerable"]]
        unans_items = [g for g in generation_per_q if not g["answerable"]]

        def _count_outcomes(items: list[dict[str, Any]]) -> dict[str, int]:
            c: dict[str, int] = {}
            for it in items:
                o = it["arms"][arm_name]["generation_outcome"]
                c[o] = c.get(o, 0) + 1
            return c

        def _count_sem(items: list[dict[str, Any]]) -> dict[str, int]:
            c: dict[str, int] = {}
            for it in items:
                s = it["arms"][arm_name]["semantic_output_kind"]
                c[s] = c.get(s, 0) + 1
            return c

        ans_f1s = [
            it["arms"][arm_name]["token_f1_proxy"]
            for it in ans_items
            if it["arms"][arm_name]["token_f1_proxy"] is not None
        ]
        ret_hits = [
            r["arms"][arm_name]["retrieval_coverage"]["all_gold_hit"]
            for r in retrieval_per_q
            if r["answerable"] and r["arms"][arm_name]["retrieval_coverage"]["all_gold_hit"] is not None
        ]
        answer_eval["arms"][arm_name] = {
            "answerable_total": len(ans_items),
            "answerable_outcomes": _count_outcomes(ans_items),
            "answerable_semantic_kinds": _count_sem(ans_items),
            "answerable_mean_token_f1_on_answered": round(sum(ans_f1s) / len(ans_f1s), 4) if ans_f1s else 0.0,
            "answerable_retrieval_all_gold_hit_rate": round(sum(ret_hits) / len(ret_hits), 4) if ret_hits else 0.0,
            "unanswerable_total": len(unans_items),
            "unanswerable_outcomes": _count_outcomes(unans_items),
            "unanswerable_semantic_kinds": _count_sem(unans_items),
        }

        cit_summary = {
            "total_claims_verified": 0,
            "structurally_supported_claims": 0,
            "fully_supported_claims_including_heuristic": 0,
            "missing_citation_claims": 0,
            "heuristic_flagged_claims": 0,
            "not_applicable_abstentions": 0,
            "answers_with_unsupported_numbers": 0,
            "answers_with_fabricated_quotes": 0,
        }
        for it in generation_per_q:
            v = it["arms"][arm_name]["citation_verification"]
            if v.get("verification_status") == "not_applicable":
                cit_summary["not_applicable_abstentions"] += 1
            else:
                cit_summary["total_claims_verified"] += v.get("n_claims", 0)
                cit_summary["structurally_supported_claims"] += v.get("n_structurally_supported_claims", 0)
                cit_summary["fully_supported_claims_including_heuristic"] += v.get("n_supported_claims", 0)
                cit_summary["missing_citation_claims"] += v.get("n_missing_citation_claims", 0)
                cit_summary["heuristic_flagged_claims"] += v.get("n_heuristic_flagged_claims", 0)
                if v.get("n_unsupported_numbers", 0) > 0:
                    cit_summary["answers_with_unsupported_numbers"] += 1
                if v.get("n_fabricated_quotes", 0) > 0:
                    cit_summary["answers_with_fabricated_quotes"] += 1
        citation_eval["arms"][arm_name] = cit_summary

    # Paired bootstrap comparisons (seed=42, 1000 resamples)
    def _vec_ret(arm: str) -> list[int]:
        return [
            int(r["arms"][arm]["retrieval_coverage"]["all_gold_hit"] or 0)
            for r in retrieval_per_q if r["answerable"]
        ]

    def _vec_gate_ans(arm: str) -> list[int]:
        return [
            1 if g["arms"][arm]["generation_outcome"] == "answered_with_citations" else 0
            for g in generation_per_q if g["answerable"]
        ]

    def _vec_clean_abst(arm: str) -> list[int]:
        return [
            1 if g["arms"][arm]["semantic_output_kind"] == "clean_explicit_abstention" else 0
            for g in generation_per_q if not g["answerable"]
        ]

    paired = {
        "n_resamples": 1000,
        "seed": 42,
        "comparisons": {
            "arm_b_vs_arm_a_retrieval_all_gold_hit": paired_bootstrap_recall_diff(_vec_ret("arm_b_v2_sidecar"), _vec_ret("arm_a_v2_only"), 1000, 42),
            "arm_b_vs_arm_a_answerable_gate_passed": paired_bootstrap_recall_diff(_vec_gate_ans("arm_b_v2_sidecar"), _vec_gate_ans("arm_a_v2_only"), 1000, 42),
            "arm_c_vs_arm_a_answerable_gate_passed": paired_bootstrap_recall_diff(_vec_gate_ans("arm_c_v2_budget_control"), _vec_gate_ans("arm_a_v2_only"), 1000, 42),
            "arm_b_vs_arm_c_answerable_gate_passed": paired_bootstrap_recall_diff(_vec_gate_ans("arm_b_v2_sidecar"), _vec_gate_ans("arm_c_v2_budget_control"), 1000, 42),
            "arm_b_vs_arm_a_unanswerable_clean_abstention": paired_bootstrap_recall_diff(_vec_clean_abst("arm_b_v2_sidecar"), _vec_clean_abst("arm_a_v2_only"), 1000, 42),
        },
    }

    # Write JSON / CSV deliverables
    mapping_summary = {
        "total_gold_spans": len(mapping_records),
        "unmapped_spans": sum(1 for r in mapping_records if r["v3_1_mapping_method"].endswith(":unmapped")),
        "ambiguous_spans": sum(1 for r in mapping_records if r["ambiguous"]),
        "requires_visual_review_spans": sum(1 for r in mapping_records if r["requires_visual_review"]),
        "high_risk_review_spans": sum(1 for r in mapping_records if r["high_risk_review"]),
        "spans": mapping_records,
    }
    (out_dir / "mapping_audit.json").write_text(json.dumps(mapping_summary, indent=2), encoding="utf-8")

    with open(out_dir / "mapping_audit.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mapping_records[0].keys()))
        writer.writeheader()
        writer.writerows(mapping_records)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model": MODEL_NAME,
        "generation_options": LLMService.DEFAULT_OPTIONS,
        "prompt_version": PROMPT_VERSION,
        "system_prompt": QA_SYSTEM_PROMPT,
        "retrieval_config": {
            "primary_k": sidecar_retriever.primary_k,
            "sidecar_pool_k": sidecar_retriever.sidecar_pool_k,
            "max_sidecar_chunks": sidecar_retriever.max_sidecar_chunks,
            "max_context_words": sidecar_retriever.max_context_words,
            "k_rrf": 60,
        },
        "paper_ids": [p["paper_id"] for p in papers_data],
        "paper_json_paths": paper_paths,
        "no_gold_exposed_to_prompts": True,
    }
    (out_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "retrieval_results.json").write_text(
        json.dumps({"run_metadata": {"paper_json_paths": paper_paths}, "questions": retrieval_per_q}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "generation_results.json").write_text(
        json.dumps({"summary": {"experiment_type": "qa_generation_exploratory"}, "questions": generation_per_q}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "answer_evaluation.json").write_text(json.dumps(answer_eval, indent=2), encoding="utf-8")
    (out_dir / "citation_evaluation.json").write_text(json.dumps(citation_eval, indent=2), encoding="utf-8")
    (out_dir / "numerical_claim_audit.json").write_text(json.dumps({"questions": numerical_per_q}, indent=2), encoding="utf-8")
    (out_dir / "paired_comparisons.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    # Human review queue CSV: all 10 unanswerable x 3 arms + answerable items that passed gate or differed
    hr_rows: list[dict[str, Any]] = []
    for g in generation_per_q:
        outcomes = {g["arms"][a]["generation_outcome"] for a in arm_names}
        include_q = (not g["answerable"]) or ("answered_with_citations" in outcomes) or (len(outcomes) > 1)
        if not include_q:
            continue
        for arm_name in arm_names:
            ad = g["arms"][arm_name]
            ev_text = "\n---\n".join(
                f"[{eid}] ({info['paper_id']} p.{info['page']} {info['section']}): {info['evidence_text']}"
                for eid, info in ad["evidence_map"].items()
            )
            hr_rows.append({
                "question_id": g["question_id"],
                "paper_id": g["paper_id"],
                "answerable": g["answerable"],
                "question_type": g["type"],
                "arm": arm_name,
                "question": g["question"],
                "expected_answer": g["expected_answer"],
                "generation_outcome": ad["generation_outcome"],
                "semantic_output_kind": ad["semantic_output_kind"],
                "raw_model_output": ad["raw_model_output"] or "",
                "post_gate_answer": ad["post_gate_qa_response"]["answer"],
                "retrieved_evidence_text": ev_text,
                "human_semantically_correct": "",
                "human_supported_by_cited_evidence": "",
                "human_correct_citation": "",
                "human_unsupported_or_fabricated": "",
                "human_correct_abstention": "",
                "human_notes": "",
            })

    with open(out_dir / "human_review_queue.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(hr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hr_rows)

    print(f"Wrote experiment outputs to {out_dir}")
    print(json.dumps(answer_eval, indent=2))
    print(json.dumps(paired, indent=2))
    return out_dir


if __name__ == "__main__":
    run_experiment()
