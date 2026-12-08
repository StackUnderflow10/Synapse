"""
Task 17: Requirement-Aware Two-Stage Evidence Selection (debug/requirement_aware_selection_experiment.py).
Phase 1: Atomic requirement decomposition + conservative chunk routing (CHUNK_01..CHUNK_05).
Phase 2: Requirement-specific sentence selection (UNIT_001..) on retained chunks.
Phase 3: Existing paragraph-aware window-1 expansion.
Phase 4: Evaluation comparing Single-Stage (A), Corrected Two-Stage (B), and Requirement-Aware (C).
Exactly 10 live Ollama calls (5 Stage-1 + 5 Stage-2).
"""
import json
import os
import sys
from typing import Literal

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ollama
from pydantic import BaseModel, ConfigDict

from app.generation.llm import LLMService
from debug.run_post_segmentation_validation import expand_structured_units
from debug.run_selector_precision_audit import (
    compute_set_metrics,
    get_gold_unit_ids_for_retrieved,
)

TARGET_IDS = ["qa_01", "qa_02", "qa_03", "qa_06", "qa_10"]


class Stage1Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    description: str
    supporting_chunks: list[str]
    status: Literal["found", "not_found_in_candidates", "uncertain"]


class Stage1RoutingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirements: list[Stage1Requirement]
    retained_chunks: list[str]
    rejected_chunks: list[str]


class Stage2Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    selected_units: list[str]
    status: Literal["supported", "not_found", "partial"]


class Stage2SelectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirements: list[Stage2Requirement]


STAGE1_SYSTEM_PROMPT = """You are a precise requirement-decomposition and chunk-routing assistant.
Given a research question and candidate passages CHUNK_01..CHUNK_05:
1. Decompose the question into 2 to 5 ATOMIC, single-topic sub-requirements (R1, R2, ...).
   - Never merge multiple distinct items (such as separate sub-questions, mechanisms, datasets/optimizers/schedules, or distinct Figure numbers) into one broad requirement.
2. For each atomic requirement, identify which CHUNK_01..CHUNK_05 IDs directly support it (or might support it).
3. Distinguish direct supporting evidence from merely related background prose.
4. False-negative chunk rejection is costly: if a chunk might contain relevant evidence, mark status="uncertain" and include it in supporting_chunks and retained_chunks. Reject a chunk ONLY when it is clearly unrelated.
5. If a specific item (e.g. a named Figure or topic) is absent from all CHUNK_01..CHUNK_05, set status="not_found_in_candidates" and supporting_chunks=[].
6. Ensure retained_chunks is the union of supporting_chunks across all "found" and "uncertain" requirements.
7. Use ONLY CHUNK_01..CHUNK_05 identifiers. Never invent IDs.
"""

STAGE2_SYSTEM_PROMPT = """You are a strict requirement-specific sentence evidence selector.
Given a question, its atomic requirements (R1, R2, ...), and ONLY the retained passages segmented into UNIT_001, UNIT_002, ... (with offsets and structural metadata), select the exact sentences supporting each requirement.

Rules:
1. Return JSON matching:
   {
     "requirements": [
       {"requirement_id": "R1", "selected_units": ["UNIT_003", "UNIT_004"], "status": "supported|not_found|partial"}
     ]
   }
2. For each requirement, select ALL sentences needed to support it completely—do not stop after the first sentence.
3. Do NOT select an entire chunk when only a few sentences support the requirement.
4. Do NOT select merely related sentences (e.g. regularization, dropout, GPU hardware, or unrelated subsections not asked by the requirement).
5. When a requirement has no supporting evidence in the retained units (e.g. status="not_found_in_candidates"), return selected_units=[] with status="not_found".
6. Use ONLY exact UNIT_### IDs from the provided list. Never invent or modify IDs.
"""


def main():
    with open("debug/post_segmentation_validation.json", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("debug/selector_precision_audit.json", encoding="utf-8") as f:
        audit_data = json.load(f)
    with open("debug/corrected_two_stage_results.json", encoding="utf-8") as f:
        task16_data = json.load(f)
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        draft = {ex["id"]: ex for ex in json.load(f)}
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    client = ollama.Client(timeout=180.0)
    results = {}
    live_calls = 0

    for qid in TARGET_IDS:
        ex = draft[qid]
        prev_qres = val_data["examples"][qid]
        question = ex["question"]
        expected_chunks = prev_qres["expected_chunks"]
        passages_summary = prev_qres["retrieved_passages"]

        print("\n" + "=" * 80)
        print(f"TASK 17 REQUIREMENT-AWARE SELECTION FOR {qid}: {question}")
        print("=" * 80)

        gold_e_unit_ids, unretrieved_ev, e_unit_map, e_chunk_units_by_eid = (
            get_gold_unit_ids_for_retrieved(passages_summary, ex["supporting_evidence"], snapshot)
        )

        # Stage 1: CHUNK_01..CHUNK_05
        chunk_label_to_info = {}
        stage1_blocks = []
        for idx, p in enumerate(passages_summary, start=1):
            clabel = f"CHUNK_{idx:02d}"
            cid = p["chunk_id"]
            chunk_label_to_info[clabel] = {
                "chunk_id": cid,
                "eid": p["eid"],
                "section": p["section"],
                "page": p["page"],
            }
            raw_doc = snapshot[cid]["document"]
            stage1_blocks.append(
                f"[{clabel}] (paper_id={snapshot[cid]['metadata']['paper_id']} | "
                f"section={p['section']} | page={p['page']})\n{raw_doc}"
            )

        stage1_user = (
            f"QUESTION:\n{question}\n\n"
            f"CANDIDATE CHUNKS:\n" + "\n\n".join(stage1_blocks) + "\n\n"
            "Decompose the question into atomic requirements and route each to CHUNK_01..CHUNK_05."
        )

        resp1 = client.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": stage1_user},
            ],
            format=Stage1RoutingOutput.model_json_schema(),
            options=dict(LLMService.DEFAULT_OPTIONS),
            keep_alive="5m",
            stream=False,
        )
        live_calls += 1
        raw_stage1 = resp1.message.content
        print(f"[Stage 1 Raw]: {raw_stage1}")

        gate = Stage1RoutingOutput.model_validate_json(raw_stage1)
        valid_clabels = set(chunk_label_to_info.keys())

        # Derive retained chunks strictly as union of supporting_chunks for found/uncertain requirements
        # (while also preserving raw gate.retained_chunks for inspection)
        union_clabels = []
        for req in gate.requirements:
            if req.status in ("found", "uncertain"):
                for c in req.supporting_chunks:
                    if c not in union_clabels:
                        union_clabels.append(c)
        if not union_clabels:
            union_clabels = list(gate.retained_chunks)

        unknown_clabels = [c for c in union_clabels if c not in valid_clabels]
        retained_clabels = list(dict.fromkeys(c for c in union_clabels if c in valid_clabels))
        retained_cids = [chunk_label_to_info[c]["chunk_id"] for c in retained_clabels]
        retained_eids = [chunk_label_to_info[c]["eid"] for c in retained_clabels]

        expected_set = set(expected_chunks)
        s1_hits = set(retained_cids) & expected_set
        s1_prec = len(s1_hits) / len(retained_cids) if retained_cids else 0.0
        s1_rec = len(s1_hits) / len(expected_set) if expected_set else 0.0

        print(
            f"Stage 1 Reqs ({len(gate.requirements)}): "
            + ", ".join(f"{r.requirement_id}({r.status}:{r.supporting_chunks})" for r in gate.requirements)
        )
        print(f"Stage 1 Retained: {retained_clabels} -> {retained_cids} (P={s1_prec:.3f}, R={s1_rec:.3f}, unknown={unknown_clabels})")

        # Stage 2: UNIT_001.. across retained chunks with offsets & structural metadata
        unit_label_to_info = {}
        stage2_blocks = []
        u_counter = 0

        for clabel in retained_clabels:
            cinfo = chunk_label_to_info[clabel]
            eid = cinfo["eid"]
            cid = cinfo["chunk_id"]
            lines = [
                f"[{clabel}] (chunk_id={cid} | paper_id={snapshot[cid]['metadata']['paper_id']} | "
                f"section={cinfo['section']} | page={cinfo['page']})"
            ]
            for e_uid in e_chunk_units_by_eid[eid]:
                u_counter += 1
                ulabel = f"UNIT_{u_counter:03d}"
                uobj = e_unit_map[e_uid]
                unit_label_to_info[ulabel] = {
                    "unit_label": ulabel,
                    "e_uid": e_uid,
                    "chunk_label": clabel,
                    **uobj,
                }
                fig_tag = f" | {uobj['figure_attribution']['figure_label']}" if uobj["figure_attribution"] else ""
                sub_tag = f" | sub={uobj['subsection']}" if uobj["subsection"] != "root" else ""
                lines.append(
                    f"  {ulabel} [type={uobj['unit_type']}, offset={uobj['start']}:{uobj['end']}{sub_tag}{fig_tag}]: {uobj['text']}"
                )
            stage2_blocks.append("\n".join(lines))

        reqs_text = "\n".join(
            f"- {r.requirement_id} (stage1_status={r.status}, chunks={r.supporting_chunks}): {r.description}"
            for r in gate.requirements
        )
        stage2_user = (
            f"QUESTION:\n{question}\n\n"
            f"ATOMIC REQUIREMENTS:\n{reqs_text}\n\n"
            f"RETAINED EVIDENCE UNITS:\n" + ("\n\n".join(stage2_blocks) if stage2_blocks else "[None]") + "\n\n"
            "Select the exact UNIT_### IDs that directly and completely support each atomic requirement."
        )

        resp2 = client.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": STAGE2_SYSTEM_PROMPT},
                {"role": "user", "content": stage2_user},
            ],
            format=Stage2SelectionOutput.model_json_schema(),
            options=dict(LLMService.DEFAULT_OPTIONS),
            keep_alive="5m",
            stream=False,
        )
        live_calls += 1
        raw_stage2 = resp2.message.content
        print(f"[Stage 2 Raw]: {raw_stage2}")

        try:
            sel_out = Stage2SelectionOutput.model_validate_json(raw_stage2)
            stage2_status = "VALID"
        except Exception as exc:
            stage2_status = f"MALFORMED: {type(exc).__name__}: {exc}"
            print(f"Stage 2 validation failed: {stage2_status}")
            results[qid] = {
                "question": question,
                "num_requirements": len(gate.requirements),
                "expected_chunks": expected_chunks,
                "stage1_routing": {
                    "raw_response": raw_stage1,
                    "requirements": [r.model_dump() for r in gate.requirements],
                    "raw_retained_chunks": gate.retained_chunks,
                    "retained_chunk_labels": retained_clabels,
                    "retained_chunk_ids": retained_cids,
                    "unknown_chunk_labels": unknown_clabels,
                    "chunk_precision": round(s1_prec, 4),
                    "chunk_recall": round(s1_rec, 4),
                },
                "stage2_selection": {
                    "status": stage2_status,
                    "raw_response": raw_stage2,
                },
            }
            continue

        valid_ulabels = []
        unknown_ulabels = []
        seen_u = set()
        for req in sel_out.requirements:
            for ul in req.selected_units:
                if ul not in unit_label_to_info:
                    if ul not in unknown_ulabels:
                        unknown_ulabels.append(ul)
                elif ul not in seen_u:
                    seen_u.add(ul)
                    valid_ulabels.append(ul)

        valid_e_uids = [unit_label_to_info[ul]["e_uid"] for ul in valid_ulabels]
        gold_e_units_in_retained = [
            uid for uid in gold_e_unit_ids if e_unit_map[uid]["evidence_group"] in retained_eids
        ]

        cond_hits = [uid for uid in valid_e_uids if uid in gold_e_units_in_retained]
        cond_prec = len(cond_hits) / len(valid_e_uids) if valid_e_uids else 0.0
        cond_rec = len(cond_hits) / len(gold_e_units_in_retained) if gold_e_units_in_retained else 0.0

        e2e_raw_metrics = compute_set_metrics(valid_e_uids, gold_e_unit_ids, e_unit_map, expected_chunks)

        # Phase 3: Existing paragraph-aware window-1 expansion
        expanded_objs = expand_structured_units(valid_e_uids, e_unit_map, e_chunk_units_by_eid, window_size=1)
        exp_e_uids = [u["unit_id"] for u in expanded_objs]
        added_e_uids = [u["unit_id"] for u in expanded_objs if u["origin"] == "expanded"]
        added_rel = [uid for uid in added_e_uids if uid in gold_e_unit_ids]
        added_irr = [uid for uid in added_e_uids if uid not in gold_e_unit_ids]
        e2e_exp_metrics = compute_set_metrics(exp_e_uids, gold_e_unit_ids, e_unit_map, expected_chunks)

        # Verify exact source & metadata integrity
        for u in expanded_objs:
            src = snapshot[u["chunk_id"]]
            assert src["document"][u["start"] : u["end"]] == u["text"]
            assert u["paper_id"] == src["metadata"]["paper_id"]
            assert u["section"] == src["metadata"]["section"]
            assert u["page"] == src["metadata"]["page"]

        print(
            f"Stage 2 Selected ({len(valid_ulabels)}): {valid_ulabels} -> {valid_e_uids} | unknown={unknown_ulabels}\n"
            f"  Conditional (within retained): P={cond_prec:.3f}, R={cond_rec:.3f}\n"
            f"  End-to-End (raw):              P={e2e_raw_metrics['unit_precision']:.3f}, R={e2e_raw_metrics['unit_recall_within_retrieved']:.3f}, irr={e2e_raw_metrics['irrelevant_unit_ratio']:.3f}\n"
            f"  End-to-End (+win1 exp, +{len(added_e_uids)}={added_e_uids}): P={e2e_exp_metrics['unit_precision']:.3f}, R={e2e_exp_metrics['unit_recall_within_retrieved']:.3f}, irr={e2e_exp_metrics['irrelevant_unit_ratio']:.3f}, +rel={added_rel}, +irr={added_irr}"
        )

        # Check requirements with retrieved evidence vs no retrieved evidence vs no selected units
        reqs_no_retrieved = [
            r.requirement_id for r in gate.requirements if r.status == "not_found_in_candidates"
        ]
        s2_by_id = {r.requirement_id: r for r in sel_out.requirements}
        reqs_retrieved_but_unselected = [
            r.requirement_id
            for r in gate.requirements
            if r.status in ("found", "uncertain")
            and (r.requirement_id not in s2_by_id or not s2_by_id[r.requirement_id].selected_units)
        ]

        results[qid] = {
            "question": question,
            "num_requirements": len(gate.requirements),
            "expected_chunks": expected_chunks,
            "gold_e_units_in_retrieved": gold_e_unit_ids,
            "gold_e_units_in_retained": gold_e_units_in_retained,
            "unretrieved_gold_evidence": [
                {"chunk_id": ev["chunk_id"], "section": ev["section"], "page": ev["page"]}
                for ev in unretrieved_ev
            ],
            "reqs_with_no_retrieved_support": reqs_no_retrieved,
            "reqs_with_retrieved_but_no_selected": reqs_retrieved_but_unselected,
            "stage1_routing": {
                "raw_response": raw_stage1,
                "requirements": [r.model_dump() for r in gate.requirements],
                "retained_chunk_labels": retained_clabels,
                "retained_chunk_ids": retained_cids,
                "unknown_chunk_labels": unknown_clabels,
                "chunk_precision": round(s1_prec, 4),
                "chunk_recall": round(s1_rec, 4),
            },
            "stage2_selection": {
                "raw_response": raw_stage2,
                "requirements": [r.model_dump() for r in sel_out.requirements],
                "selected_unit_labels": valid_ulabels,
                "selected_e_uids": valid_e_uids,
                "unknown_unit_labels": unknown_ulabels,
                "conditional_precision": round(cond_prec, 4),
                "conditional_recall": round(cond_rec, 4),
                "end_to_end_metrics": e2e_raw_metrics,
                "selected_units_detail": [unit_label_to_info[ul] for ul in valid_ulabels],
            },
            "stage3_expanded": {
                "added_e_uids": added_e_uids,
                "added_relevant_units": added_rel,
                "added_irrelevant_units": added_irr,
                "end_to_end_metrics": e2e_exp_metrics,
                "units": expanded_objs,
            },
            "baselines": {
                "A_single_stage_expanded": audit_data["per_question"][qid]["condition_B_metrics"],
                "B_corrected_two_stage_expanded": task16_data["examples"][qid]["stage3_expanded"]["end_to_end_metrics"],
            },
            "exact_source_integrity": True,
        }

    print(f"\nTotal live Ollama calls executed: {live_calls}")
    assert live_calls == 10, f"Expected 10 live calls, ran {live_calls}"

    out_path = "debug/requirement_aware_selection_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"live_ollama_calls": live_calls, "examples": results}, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
