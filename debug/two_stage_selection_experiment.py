"""
Task 15: Two-Stage Evidence Selection Experiment (debug/two_stage_selection_experiment.py).
Phase 0: Offline consistency check of qa_06 counts & precision/recall denominators.
Phase 1: Chunk relevance gate (5 live Ollama calls).
Phase 2: Sentence-level selection on retained chunks only (5 live Ollama calls).
Phase 3: Paragraph-aware window-1 expansion.
Phase 4: Evaluation against existing gold annotations & single-stage baseline.
Total live Ollama calls: exactly 10 (2 per question for qa_01, qa_02, qa_03, qa_06, qa_10).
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
from pydantic import BaseModel, ConfigDict, ValidationError

from app.generation.llm import LLMService
from debug.run_post_segmentation_validation import expand_structured_units
from debug.run_selector_precision_audit import (
    compute_set_metrics,
    get_gold_unit_ids_for_retrieved,
)
from debug.test_segmentation_and_attribution import segment_chunk_structured

TARGET_IDS = ["qa_01", "qa_02", "qa_03", "qa_06", "qa_10"]


class RequirementAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    requirement: str
    selected_chunks: list[str]
    status: Literal["found", "not_found", "uncertain"]


class ChunkGateOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirements: list[RequirementAssessment]
    retained_chunks: list[str]
    rejected_chunks: list[str]


class RequirementEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    evidence_units: list[str]


class SentenceSelectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selections: list[RequirementEvidence]
    selected_evidence_units: list[str]


STAGE1_SYSTEM_PROMPT = """You are a strict chunk-level evidence gate for research-paper QA.
Given a question and candidate passages [E1]..[E5], decompose the question into explicit sub-requirements (R1, R2, ...) and identify ONLY the chunks that DIRECTLY support each requirement.

Rules:
1. Return JSON matching:
   {
     "requirements": [{"requirement_id": "R1", "requirement": "...", "selected_chunks": ["E1"], "status": "found|not_found|uncertain"}],
     "retained_chunks": ["E1"],
     "rejected_chunks": ["E2", "E3", "E4", "E5"]
   }
2. Distinguish directly supporting evidence from merely related background information.
3. Do NOT retain a chunk solely because it shares a broad section label (e.g. "training" or "why_self_attention") or similar keywords.
4. For multi-part questions (e.g. specific datasets/optimizer/LR schedule, or specific Figures 3, 4, 5), check each part independently. If a required item (like Figure 4) is absent from E1..E5, mark that requirement "not_found" with selected_chunks=[].
5. Allow one requirement to have multiple supporting chunks when genuinely needed.
6. Only use chunk IDs from E1..E5. Never invent IDs.
"""

STAGE2_SYSTEM_PROMPT = """You are a strict sentence-level evidence selector.
Given a question, its decomposed requirements, and ONLY the retained evidence passages with pre-segmented sentence units (e.g. E1.S2), select the MINIMUM set of unit IDs that directly support each requirement.

Rules:
1. Return JSON matching:
   {
     "selections": [{"requirement_id": "R1", "evidence_units": ["E1.S2"]}],
     "selected_evidence_units": ["E1.S2"]
   }
2. Select evidence for every available requirement, including causal explanations (e.g. why scaling is needed) and key mechanisms (e.g. masking, sub-layers, dimensions).
3. Do NOT select merely related background sentences, unrelated subsections, or extra topics not asked by the question (e.g. do not select dropout/GPU hardware if only datasets, optimizer, and LR schedule are asked).
4. Only use exact unit IDs present in the provided passages. Never invent IDs.
5. Return an empty list if no supporting sentence exists for a requirement.
"""


def phase0_consistency_check(val_data, audit_data, draft):
    """Verify qa_06 counts and precision/recall denominators offline."""
    qa06_val = val_data["examples"]["qa_06"]
    qa06_aud = audit_data["per_question"]["qa_06"]
    sel_ids = qa06_val["condition_A"]["unit_ids"]
    cat_b = qa06_aud["failure_categories"]["B_valid_non_gold_chunk_ids"]
    cat_c = qa06_aud["failure_categories"]["C_valid_gold_chunk_irrelevant_ids"]
    gold_hits = qa06_aud["condition_A_metrics"]["relevant_units"]

    assert len(sel_ids) == 17, f"Expected 17 qa_06 selected units, got {len(sel_ids)}"
    assert len(cat_b) == 4 and len(cat_c) == 7 and len(gold_hits) == 6
    assert len(cat_b) + len(cat_c) + len(gold_hits) == len(sel_ids)
    assert abs(qa06_aud["condition_A_metrics"]["unit_precision"] - 6 / 17) < 1e-3

    return {
        "qa_06_total_selected": len(sel_ids),
        "qa_06_gold_unit_hits": len(gold_hits),
        "qa_06_cat_b_non_gold_chunk": len(cat_b),
        "qa_06_cat_c_gold_chunk_irrelevant": len(cat_c),
        "denominators": {
            "stage1_chunk_precision": "|retained_chunks ∩ expected_chunks| / |retained_chunks|",
            "stage1_chunk_recall": "|retained_chunks ∩ expected_chunks| / |expected_chunks|",
            "stage2_unit_precision": "|selected_units ∩ gold_units_in_retrieved| / |selected_units|",
            "stage2_unit_recall_within_retrieved": "|selected_units ∩ gold_units_in_retrieved| / |gold_units_in_retrieved|",
        },
        "verified": True,
    }


def main():
    with open("debug/post_segmentation_validation.json", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("debug/selector_precision_audit.json", encoding="utf-8") as f:
        audit_data = json.load(f)
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        draft = {ex["id"]: ex for ex in json.load(f)}
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    p0 = phase0_consistency_check(val_data, audit_data, draft)
    print("=== PHASE 0: OFFLINE CONSISTENCY CHECK ===")
    print(json.dumps(p0, indent=2))

    client = ollama.Client(timeout=180.0)
    two_stage_results = {}
    live_call_count = 0

    for qid in TARGET_IDS:
        ex = draft[qid]
        prev_qres = val_data["examples"][qid]
        question = ex["question"]
        expected_chunks = prev_qres["expected_chunks"]
        passages_summary = prev_qres["retrieved_passages"]

        print("\n" + "=" * 80)
        print(f"TWO-STAGE SELECTION FOR {qid}: {question}")
        print("=" * 80)

        # Rebuild deterministic segmented units from the exact same top_k=5 passages
        gold_unit_ids, unretrieved_ev, unit_map, chunk_units_by_eid = (
            get_gold_unit_ids_for_retrieved(passages_summary, ex["supporting_evidence"], snapshot)
        )
        eid_to_cid = {p["eid"]: p["chunk_id"] for p in passages_summary}
        valid_eids = set(eid_to_cid.keys())

        # Build Stage-1 prompt blocks
        stage1_blocks = []
        for p in passages_summary:
            eid = p["eid"]
            cid = p["chunk_id"]
            chunk_text_lines = [
                f"[{eid}] (chunk_id={cid} | paper={snapshot[cid]['metadata']['paper_id']} | "
                f"section={p['section']} | page={p['page']})"
            ]
            for uid in chunk_units_by_eid[eid]:
                u = unit_map[uid]
                fig_tag = f" [{u['figure_attribution']['figure_label']}]" if u["figure_attribution"] else ""
                chunk_text_lines.append(f"  {uid}{fig_tag}: {u['text']}")
            stage1_blocks.append("\n".join(chunk_text_lines))

        stage1_user = (
            f"QUESTION:\n{question}\n\n"
            f"CANDIDATE CHUNKS:\n" + "\n\n".join(stage1_blocks) + "\n\n"
            "Decompose the question into requirements and retain only directly supporting chunks."
        )

        # --- LIVE CALL 1: Stage-1 Chunk Relevance Gate ---
        resp1 = client.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": stage1_user},
            ],
            format=ChunkGateOutput.model_json_schema(),
            options=dict(LLMService.DEFAULT_OPTIONS),
            keep_alive="5m",
            stream=False,
        )
        live_call_count += 1
        raw_stage1 = resp1.message.content
        print(f"[Stage 1 Raw]: {raw_stage1}")

        gate = ChunkGateOutput.model_validate_json(raw_stage1)
        unknown_eids = [e for e in gate.retained_chunks if e not in valid_eids]
        retained_eids = list(dict.fromkeys(e for e in gate.retained_chunks if e in valid_eids))
        rejected_eids = [p["eid"] for p in passages_summary if p["eid"] not in retained_eids]

        retained_cids = [eid_to_cid[e] for e in retained_eids]
        expected_set = set(expected_chunks)
        s1_hits = set(retained_cids) & expected_set
        s1_prec = len(s1_hits) / len(retained_cids) if retained_cids else 0.0
        s1_rec = len(s1_hits) / len(expected_set) if expected_set else 0.0

        print(f"Stage 1 Retained: {retained_eids} -> {retained_cids} (P={s1_prec:.3f}, R={s1_rec:.3f}, unknown={unknown_eids})")

        # --- LIVE CALL 2: Stage-2 Sentence-Level Selection ---
        retained_unit_map = {
            uid: u for uid, u in unit_map.items() if u["evidence_group"] in retained_eids
        }
        stage2_blocks = [
            stage1_blocks[idx]
            for idx, p in enumerate(passages_summary)
            if p["eid"] in retained_eids
        ]
        reqs_text = "\n".join(
            f"- {r.requirement_id} (status={r.status}, chunks={r.selected_chunks}): {r.requirement}"
            for r in gate.requirements
        )
        stage2_user = (
            f"QUESTION:\n{question}\n\n"
            f"DECOMPOSED REQUIREMENTS:\n{reqs_text}\n\n"
            f"RETAINED EVIDENCE PASSAGES:\n" + "\n\n".join(stage2_blocks) + "\n\n"
            "Select the minimum valid unit IDs that directly support each available requirement."
        )

        resp2 = client.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": STAGE2_SYSTEM_PROMPT},
                {"role": "user", "content": stage2_user},
            ],
            format=SentenceSelectionOutput.model_json_schema(),
            options=dict(LLMService.DEFAULT_OPTIONS),
            keep_alive="5m",
            stream=False,
        )
        live_call_count += 1
        raw_stage2 = resp2.message.content
        print(f"[Stage 2 Raw]: {raw_stage2}")

        sel_out = SentenceSelectionOutput.model_validate_json(raw_stage2)

        # Combine union of selected_evidence_units + per-requirement selections, validating against retained_unit_map
        all_raw_uids = list(sel_out.selected_evidence_units)
        for s in sel_out.selections:
            for uid in s.evidence_units:
                if uid not in all_raw_uids:
                    all_raw_uids.append(uid)

        valid_uids = []
        unknown_uids = []
        seen = set()
        for uid in all_raw_uids:
            if uid not in retained_unit_map:
                unknown_uids.append(uid)
            elif uid not in seen:
                seen.add(uid)
                valid_uids.append(uid)

        # Phase 3: Paragraph-aware window-1 expansion
        cond_a = expand_structured_units(valid_uids, unit_map, chunk_units_by_eid, window_size=0)
        cond_b = expand_structured_units(valid_uids, unit_map, chunk_units_by_eid, window_size=1)

        for u in cond_a + cond_b:
            src = snapshot[u["chunk_id"]]
            assert src["document"][u["start"] : u["end"]] == u["text"]
            assert u["paper_id"] == src["metadata"]["paper_id"]
            assert u["section"] == src["metadata"]["section"]
            assert u["page"] == src["metadata"]["page"]

        sel_ids_list = [u["unit_id"] for u in cond_a]
        exp_ids_list = [u["unit_id"] for u in cond_b]
        added_ids_list = [u["unit_id"] for u in cond_b if u["origin"] == "expanded"]

        m_a = compute_set_metrics(sel_ids_list, gold_unit_ids, unit_map, expected_chunks)
        m_b = compute_set_metrics(exp_ids_list, gold_unit_ids, unit_map, expected_chunks)
        added_rel = [uid for uid in added_ids_list if uid in gold_unit_ids]
        added_irr = [uid for uid in added_ids_list if uid not in gold_unit_ids]

        print(
            f"Stage 2 Selected ({len(sel_ids_list)}): {sel_ids_list} | unknown={unknown_uids}\n"
            f"  Unit P={m_a['unit_precision']:.3f}, R={m_a['unit_recall_within_retrieved']:.3f}, irr_ratio={m_a['irrelevant_unit_ratio']:.3f}"
        )
        print(
            f"Stage 3 Expanded ({len(exp_ids_list)}, +{len(added_ids_list)}={added_ids_list}):\n"
            f"  Unit P={m_b['unit_precision']:.3f}, R={m_b['unit_recall_within_retrieved']:.3f}, irr_ratio={m_b['irrelevant_unit_ratio']:.3f}, +rel={added_rel}, +irr={added_irr}"
        )

        two_stage_results[qid] = {
            "question": question,
            "expected_chunks": expected_chunks,
            "gold_unit_ids_in_retrieved": gold_unit_ids,
            "unretrieved_gold_evidence": [
                {"chunk_id": ev["chunk_id"], "section": ev["section"], "page": ev["page"]}
                for ev in unretrieved_ev
            ],
            "stage1_chunk_gate": {
                "raw_response": raw_stage1,
                "requirements": [r.model_dump() for r in gate.requirements],
                "retained_eids": retained_eids,
                "retained_chunk_ids": retained_cids,
                "rejected_eids": rejected_eids,
                "unknown_eids": unknown_eids,
                "chunk_precision": round(s1_prec, 4),
                "chunk_recall": round(s1_rec, 4),
            },
            "stage2_sentence_selection": {
                "raw_response": raw_stage2,
                "per_requirement": [s.model_dump() for s in sel_out.selections],
                "valid_selected_ids": sel_ids_list,
                "unknown_unit_ids": unknown_uids,
                "metrics": m_a,
                "units": cond_a,
            },
            "stage3_expanded": {
                "added_unit_ids": added_ids_list,
                "added_relevant_units": added_rel,
                "added_irrelevant_units": added_irr,
                "metrics": m_b,
                "units": cond_b,
            },
            "single_stage_baseline": {
                "condition_A": audit_data["per_question"][qid]["condition_A_metrics"],
                "condition_B": audit_data["per_question"][qid]["condition_B_metrics"],
            },
            "exact_source_reconstruction": True,
        }

    print(f"\nTotal live Ollama calls executed: {live_call_count}")
    assert live_call_count == 10, f"Expected 10 live calls, ran {live_call_count}"

    out_path = "debug/two_stage_selection_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "phase0_consistency_check": p0,
                "live_ollama_calls": live_call_count,
                "examples": two_stage_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
