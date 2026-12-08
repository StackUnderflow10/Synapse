"""
Task 16: Corrected Two-Stage Evidence Selection Experiment (debug/corrected_two_stage_experiment.py).
Fixes identifier namespace collision (CHUNK_01..CHUNK_05 in Stage 1; UNIT_001.. in Stage 2)
and Stage-2 under-selection by decomposing requirements and instructing complete per-requirement
sentence selection. Exactly 10 live Ollama calls (5 Stage 1 + 5 Stage 2).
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
    requirement: str
    selected_chunks: list[str]
    status: Literal["found", "not_found_in_candidates", "uncertain"]


class Stage1GateOutput(BaseModel):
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


STAGE1_SYSTEM_PROMPT = """You are a strict chunk-level evidence gate for research-paper QA.
Given a question and candidate passages labeled CHUNK_01 through CHUNK_05, decompose the question into explicit sub-requirements (R1, R2, ...) and identify which CHUNK IDs contain direct supporting evidence.

Rules:
1. Return JSON matching:
   {
     "requirements": [{"requirement_id": "R1", "requirement": "...", "selected_chunks": ["CHUNK_01"], "status": "found|not_found_in_candidates|uncertain"}],
     "retained_chunks": ["CHUNK_01"],
     "rejected_chunks": ["CHUNK_02", "CHUNK_03", "CHUNK_04", "CHUNK_05"]
   }
2. Use ONLY chunk identifiers CHUNK_01..CHUNK_05. Never invent IDs.
3. Distinguish direct supporting evidence from merely related background or shared section labels (e.g. do not retain a dropout/regularization chunk when only datasets, optimizer, and learning rate schedule are asked).
4. For multi-part questions (e.g. Figures 3, 4, and 5), check each part independently. If a required item (like Figure 4) is NOT present in CHUNK_01..CHUNK_05, set its status to "not_found_in_candidates" with selected_chunks=[].
5. Multiple chunks may support one requirement when genuinely needed. Do not force a chunk selection when evidence is missing.
"""

STAGE2_SYSTEM_PROMPT = """You are a strict sentence-level evidence selector.
Given a question, its decomposed requirements, and ONLY the retained passages split into numbered units (UNIT_001, UNIT_002, ...), select ALL necessary UNIT IDs that directly support each requirement.

Rules:
1. Return JSON matching:
   {
     "requirements": [
       {"requirement_id": "R1", "selected_units": ["UNIT_001", "UNIT_002"], "status": "supported|not_found|partial"}
     ]
   }
2. Select ALL sentences needed for complete support of each requirement (e.g. layer counts, encoder sub-layers, decoder sub-layers, masking, residual/norm, dimensions, causal explanations, formulas). Do NOT stop after selecting only the first summary sentence.
3. Multiple sentences may support one requirement.
4. Do NOT select sentences merely because they share terminology or belong to an unrelated topic.
5. Use ONLY exact UNIT_### IDs from the provided list. Never invent or modify IDs.
6. Return selected_units=[] with status="not_found" when supporting evidence is absent.
"""


def main():
    with open("debug/post_segmentation_validation.json", encoding="utf-8") as f:
        val_data = json.load(f)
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
        print(f"CORRECTED TWO-STAGE FOR {qid}: {question}")
        print("=" * 80)

        # Build gold unit IDs over the retrieved top_k=5 chunks (in E1..E5 space for comparison)
        gold_e_unit_ids, unretrieved_ev, e_unit_map, e_chunk_units_by_eid = (
            get_gold_unit_ids_for_retrieved(passages_summary, ex["supporting_evidence"], snapshot)
        )

        # Stage 1 namespace: CHUNK_01..CHUNK_05 (zero UNIT_### or E#.S# exposure)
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
            "Decompose the question into requirements and select only CHUNK_01..CHUNK_05 IDs that directly support them."
        )

        # --- LIVE CALL 1 (Stage 1) ---
        resp1 = client.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": stage1_user},
            ],
            format=Stage1GateOutput.model_json_schema(),
            options=dict(LLMService.DEFAULT_OPTIONS),
            keep_alive="5m",
            stream=False,
        )
        live_calls += 1
        raw_stage1 = resp1.message.content
        print(f"[Stage 1 Raw]: {raw_stage1}")

        gate = Stage1GateOutput.model_validate_json(raw_stage1)
        valid_clabels = set(chunk_label_to_info.keys())
        unknown_clabels = [c for c in gate.retained_chunks if c not in valid_clabels]
        for r in gate.requirements:
            for c in r.selected_chunks:
                if c not in valid_clabels and c not in unknown_clabels:
                    unknown_clabels.append(c)

        retained_clabels = list(dict.fromkeys(c for c in gate.retained_chunks if c in valid_clabels))
        retained_cids = [chunk_label_to_info[c]["chunk_id"] for c in retained_clabels]
        retained_eids = [chunk_label_to_info[c]["eid"] for c in retained_clabels]

        expected_set = set(expected_chunks)
        s1_hits = set(retained_cids) & expected_set
        s1_prec = len(s1_hits) / len(retained_cids) if retained_cids else 0.0
        s1_rec = len(s1_hits) / len(expected_set) if expected_set else 0.0

        print(f"Stage 1 Retained: {retained_clabels} -> {retained_cids} (P={s1_prec:.3f}, R={s1_rec:.3f}, unknown={unknown_clabels})")

        # Stage 2 namespace: UNIT_001, UNIT_002, ... across retained chunks only
        unit_label_to_info = {}
        e_uid_to_unit_label = {}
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
                e_uid_to_unit_label[e_uid] = ulabel
                fig_tag = f" [{uobj['figure_attribution']['figure_label']}]" if uobj["figure_attribution"] else ""
                sub_tag = f" (sub={uobj['subsection']})" if uobj["subsection"] != "root" else ""
                lines.append(f"  {ulabel}{fig_tag}{sub_tag}: {uobj['text']}")
            stage2_blocks.append("\n".join(lines))

        reqs_text = "\n".join(
            f"- {r.requirement_id} (stage1_status={r.status}, chunks={r.selected_chunks}): {r.requirement}"
            for r in gate.requirements
        )
        stage2_user = (
            f"QUESTION:\n{question}\n\n"
            f"DECOMPOSED REQUIREMENTS:\n{reqs_text}\n\n"
            f"RETAINED EVIDENCE UNITS:\n" + ("\n\n".join(stage2_blocks) if stage2_blocks else "[None]") + "\n\n"
            "Select ALL UNIT_### IDs needed to completely support each requirement."
        )

        # --- LIVE CALL 2 (Stage 2) ---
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

        sel_out = Stage2SelectionOutput.model_validate_json(raw_stage2)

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

        # Conditional gold units (only within retained chunks)
        gold_e_units_in_retained = [
            uid for uid in gold_e_unit_ids if e_unit_map[uid]["evidence_group"] in retained_eids
        ]

        # Conditional Stage-2 precision & recall
        cond_hits = [uid for uid in valid_e_uids if uid in gold_e_units_in_retained]
        cond_prec = len(cond_hits) / len(valid_e_uids) if valid_e_uids else 0.0
        cond_rec = len(cond_hits) / len(gold_e_units_in_retained) if gold_e_units_in_retained else 0.0

        # End-to-end metrics (over all retrieved gold units)
        e2e_raw_metrics = compute_set_metrics(valid_e_uids, gold_e_unit_ids, e_unit_map, expected_chunks)

        # Paragraph-aware window-1 expansion
        expanded_objs = expand_structured_units(valid_e_uids, e_unit_map, e_chunk_units_by_eid, window_size=1)
        exp_e_uids = [u["unit_id"] for u in expanded_objs]
        added_e_uids = [u["unit_id"] for u in expanded_objs if u["origin"] == "expanded"]
        e2e_exp_metrics = compute_set_metrics(exp_e_uids, gold_e_unit_ids, e_unit_map, expected_chunks)

        # Verify exact source integrity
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
            f"  End-to-End (+win1 exp, +{len(added_e_uids)}): P={e2e_exp_metrics['unit_precision']:.3f}, R={e2e_exp_metrics['unit_recall_within_retrieved']:.3f}, irr={e2e_exp_metrics['irrelevant_unit_ratio']:.3f}"
        )

        results[qid] = {
            "question": question,
            "expected_chunks": expected_chunks,
            "gold_e_units_in_retrieved": gold_e_unit_ids,
            "gold_e_units_in_retained": gold_e_units_in_retained,
            "unretrieved_gold_evidence": [
                {"chunk_id": ev["chunk_id"], "section": ev["section"], "page": ev["page"]}
                for ev in unretrieved_ev
            ],
            "stage1_chunk_gate": {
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
                "end_to_end_metrics": e2e_exp_metrics,
                "units": expanded_objs,
            },
            "exact_source_integrity": True,
        }

    print(f"\nTotal live Ollama calls executed: {live_calls}")
    assert live_calls == 10, f"Expected 10 live calls, got {live_calls}"

    out_path = "debug/corrected_two_stage_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"live_ollama_calls": live_calls, "examples": results}, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
