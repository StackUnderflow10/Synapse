"""
Post-Segmentation & Figure-Attribution Validation (debug/run_post_segmentation_validation.py).
Runs exactly 5 live Qwen2.5:3b extractive-selection calls (qa_01, qa_02, qa_03, qa_06, qa_10)
using segment_chunk_structured from debug/test_segmentation_and_attribution.py, plus a
deterministic retrieval audit for qa_10 at top_k=5, 10, 15.
"""
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ollama
from pydantic import ValidationError

from app.generation.llm import LLMService
from app.retrieval.retriever import PaperRetriever
from debug.test_extractive_selection import (
    EXTRACTIVE_SYSTEM_PROMPT,
    ExtractiveSelection,
)
from debug.test_segmentation_and_attribution import segment_chunk_structured

TARGET_IDS = ["qa_01", "qa_02", "qa_03", "qa_06", "qa_10"]


def expand_structured_units(selected_ids, unit_map, chunk_units_by_eid, window_size=1):
    """
    Paragraph- and subsection-aware expansion over segmented evidence_units.
    Expands only within the same chunk, same block_id, and same subsection,
    never pulling in unselected figure_caption / table_caption units.
    """
    selected_set = set(selected_ids)
    included_set = set(uid for uid in selected_ids if uid in unit_map)

    if window_size > 0:
        for uid in selected_ids:
            if uid not in unit_map:
                continue
            anchor = unit_map[uid]
            eid = anchor["evidence_group"]
            chunk_uids = chunk_units_by_eid[eid]
            pos = chunk_uids.index(uid)

            for offset in range(-window_size, window_size + 1):
                if offset == 0:
                    continue
                cand_pos = pos + offset
                if not (0 <= cand_pos < len(chunk_uids)):
                    continue
                cand_uid = chunk_uids[cand_pos]
                cand = unit_map[cand_uid]

                if cand["unit_type"] in ("figure_caption", "table_caption"):
                    continue
                if cand["block_id"] != anchor["block_id"]:
                    continue
                if cand["subsection"] != anchor["subsection"]:
                    continue

                included_set.add(cand_uid)

    result = []
    for eid, chunk_uids in chunk_units_by_eid.items():
        for uid in chunk_uids:
            if uid in included_set:
                u = unit_map[uid]
                result.append({
                    "unit_id": u["id"],
                    "origin": "selected" if uid in selected_set else "expanded",
                    "unit_type": u["unit_type"],
                    "block_id": u["block_id"],
                    "subsection": u["subsection"],
                    "figure_attribution": u["figure_attribution"],
                    "chunk_id": u["chunk_id"],
                    "paper_id": u["paper_id"],
                    "section": u["section"],
                    "page": u["page"],
                    "start": u["start"],
                    "end": u["end"],
                    "text": u["text"],
                })
    return result


def main():
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        dataset = {ex["id"]: ex for ex in json.load(f)}
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    retriever = PaperRetriever()
    client = ollama.Client(timeout=180.0)

    results = {}

    for qid in TARGET_IDS:
        ex = dataset[qid]
        question = ex["question"]
        expected_chunks = [ev["chunk_id"] for ev in ex["supporting_evidence"]]

        print("\n" + "=" * 80)
        print(f"RUNNING {qid}: {question}")
        print("=" * 80)

        passages = retriever.retrieve(question, top_k=5)

        unit_map = {}
        chunk_units_by_eid = {}
        prompt_blocks = []
        retrieved_summary = []

        for p_idx, p in enumerate(passages, start=1):
            eid = f"E{p_idx}"
            meta = p["metadata"]
            cid = p.get("chunk_id")
            raw_text = p["text"]

            stream, ev_units, trailing = segment_chunk_structured(raw_text, meta, eid, cid)
            reconstructed = "".join(it["sep_before"] + it["text"] for it in stream) + trailing
            assert reconstructed == raw_text, f"Reconstruction failed for {cid}"

            ordered_uids = []
            block_lines = [
                f"[{eid}] (Paper: {meta['paper_id']} | Section: {meta['section']} | Page: {meta['page']})"
            ]
            for u in ev_units:
                uid = u["id"]
                unit_map[uid] = u
                ordered_uids.append(uid)
                fig_tag = f" [{u['figure_attribution']['figure_label']}]" if u["figure_attribution"] else ""
                block_lines.append(f"  {uid}{fig_tag}: {u['text']}")

            chunk_units_by_eid[eid] = ordered_uids
            prompt_blocks.append("\n".join(block_lines))
            retrieved_summary.append({
                "eid": eid,
                "chunk_id": cid,
                "section": meta["section"],
                "page": meta["page"],
                "distance": p["distance"],
                "num_evidence_units": len(ordered_uids),
                "is_expected_chunk": cid in expected_chunks,
            })

        print("Retrieved passages:")
        for rs in retrieved_summary:
            print(
                f"  [{rs['eid']}] {rs['chunk_id']} ({rs['section']}, p.{rs['page']}, "
                f"dist={rs['distance']:.4f}, units={rs['num_evidence_units']}, gold={rs['is_expected_chunk']})"
            )

        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"AVAILABLE EVIDENCE UNITS:\n" + "\n\n".join(prompt_blocks) + "\n\n"
            "Select the smallest set of unit IDs that directly answers the question."
        )

        # Exactly one live Qwen call per question
        response = client.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": EXTRACTIVE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            format=ExtractiveSelection.model_json_schema(),
            options=dict(LLMService.DEFAULT_OPTIONS),
            keep_alive="5m",
            stream=False,
        )

        raw_content = response.message.content
        print(f"\nRaw Qwen response: {raw_content}")

        try:
            parsed = ExtractiveSelection.model_validate_json(raw_content)
            pydantic_status = "VALID"
        except ValidationError as exc:
            pydantic_status = f"INVALID: {exc}"
            results[qid] = {"pydantic_status": pydantic_status, "raw_response": raw_content}
            continue

        valid_ids = []
        unknown_ids = []
        duplicates = []
        seen = set()
        for uid in parsed.selected_evidence_units:
            if uid not in unit_map:
                unknown_ids.append(uid)
            elif uid in seen:
                duplicates.append(uid)
            else:
                seen.add(uid)
                valid_ids.append(uid)

        irrelevant_chunk_selected_ids = [
            uid for uid in valid_ids if unit_map[uid]["chunk_id"] not in expected_chunks
        ]

        cond_a = expand_structured_units(valid_ids, unit_map, chunk_units_by_eid, window_size=0)
        cond_b = expand_structured_units(valid_ids, unit_map, chunk_units_by_eid, window_size=1)

        # Verify exact substring and metadata integrity
        for u in cond_a + cond_b:
            src = snapshot[u["chunk_id"]]
            assert src["document"][u["start"] : u["end"]] == u["text"]
            assert u["paper_id"] == src["metadata"]["paper_id"]
            assert u["section"] == src["metadata"]["section"]
            assert u["page"] == src["metadata"]["page"]

        added_ids = [u["unit_id"] for u in cond_b if u["origin"] == "expanded"]
        print(f"Valid IDs ({len(valid_ids)}): {valid_ids}")
        print(f"Unknown IDs ({len(unknown_ids)}): {unknown_ids}")
        print(f"Selected IDs from non-gold chunks: {irrelevant_chunk_selected_ids}")
        print(f"Condition B added ({len(added_ids)}): {added_ids}")
        print("\nCondition B Units:")
        for u in cond_b:
            tag = "[SELECTED]" if u["origin"] == "selected" else "[EXPANDED]"
            fig = f" | {u['figure_attribution']['figure_label']}" if u["figure_attribution"] else ""
            print(f"  {tag} {u['unit_id']} (sub={u['subsection']}{fig}): {u['text']}")

        results[qid] = {
            "question": question,
            "required_facts": ex["required_facts"],
            "expected_chunks": expected_chunks,
            "retrieved_passages": retrieved_summary,
            "pydantic_status": pydantic_status,
            "raw_response": raw_content,
            "raw_selected_ids": parsed.selected_evidence_units,
            "valid_selected_ids": valid_ids,
            "unknown_ids": unknown_ids,
            "duplicate_ids": duplicates,
            "irrelevant_chunk_selected_ids": irrelevant_chunk_selected_ids,
            "exact_source_reconstruction": True,
            "condition_A": {
                "total_units": len(cond_a),
                "unit_ids": [u["unit_id"] for u in cond_a],
                "units": cond_a,
            },
            "condition_B": {
                "total_units": len(cond_b),
                "selected_count": len(cond_a),
                "expanded_count": len(added_ids),
                "unit_ids": [u["unit_id"] for u in cond_b],
                "added_unit_ids": added_ids,
                "units": cond_b,
            },
        }

    # Special deterministic retrieval audit for qa_10 at top_k=5, 10, 15 (zero Qwen calls)
    qa10_q = dataset["qa_10"]["question"]
    top15 = retriever.retrieve(qa10_q, top_k=15)
    qa10_audit = {
        "question": qa10_q,
        "top_k_15_ranking": [
            {
                "rank": idx,
                "chunk_id": p.get("chunk_id"),
                "section": p["metadata"]["section"],
                "page": p["metadata"]["page"],
                "distance": p["distance"],
            }
            for idx, p in enumerate(top15, start=1)
        ],
        "figure_4_chunk_id": "1706.03762_chunk_24",
        "figure_4_rank": next(
            (idx for idx, p in enumerate(top15, start=1) if p.get("chunk_id") == "1706.03762_chunk_24"),
            None,
        ),
        "in_top_5": any(p.get("chunk_id") == "1706.03762_chunk_24" for p in top15[:5]),
        "in_top_10": any(p.get("chunk_id") == "1706.03762_chunk_24" for p in top15[:10]),
        "in_top_15": any(p.get("chunk_id") == "1706.03762_chunk_24" for p in top15[:15]),
    }

    print("\n" + "=" * 80)
    print("qa_10 DETERMINISTIC RETRIEVAL AUDIT (top_k=5, 10, 15)")
    print("=" * 80)
    print(f"  Figure 4 (chunk_24) rank: {qa10_audit['figure_4_rank']} | in_top_5={qa10_audit['in_top_5']}, in_top_10={qa10_audit['in_top_10']}, in_top_15={qa10_audit['in_top_15']}")
    for row in qa10_audit["top_k_15_ranking"]:
        print(f"  Rank {row['rank']:>2}: {row['chunk_id']} ({row['section']}, p.{row['page']}, dist={row['distance']:.4f})")

    out_path = "debug/post_segmentation_validation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "examples": results,
                "qa_10_retrieval_audit": qa10_audit,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved full validation output to {out_path}")


if __name__ == "__main__":
    main()
