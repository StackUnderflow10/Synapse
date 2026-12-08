"""
Multi-Question Paragraph-Aware Expansion Validation (debug/test_multi_question_expansion.py).
Runs exactly 4 live Qwen2.5:3b extractive-selection calls (qa_02, qa_03, qa_06, qa_10)
and compares Condition A (directly selected) vs Condition B (paragraph-aware window_1).
Also includes a separate lossless mixed-unit subsection-splitting diagnostic.
"""
import json
import os
import re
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
from debug.test_paragraph_context_expansion import (
    SUBSECTION_RE,
    classify_and_annotate_units,
    expand_paragraph_aware,
)
from debug.test_sentence_evidence_generation import (
    reconstruct_from_units,
    segment_passage_exact,
)

TARGET_IDS = ["qa_02", "qa_03", "qa_06", "qa_10"]


def run_mixed_unit_diagnostic(snapshot):
    """
    Separate diagnostic: test whether mixed units like E1.S13 in chunk_5
    ("... less than i. 3.2 Attention ...") can be split losslessly at inline
    subsection headings without changing qa_01 experiment results.
    """
    chunk_5 = snapshot["1706.03762_chunk_5"]["document"]
    units, _ = segment_passage_exact(chunk_5)
    mixed_unit = next(u["text"] for u in units if "3.2 Attention" in u["text"])

    match = SUBSECTION_RE.search(mixed_unit)
    if not match:
        return {"found": False}

    split_idx = match.start()
    part_before = mixed_unit[:split_idx].rstrip()
    sep = mixed_unit[len(part_before):split_idx]
    part_heading_and_after = mixed_unit[split_idx:]
    reconstructed = part_before + sep + part_heading_and_after

    return {
        "found": True,
        "original_unit": mixed_unit,
        "split_part_1": part_before,
        "separator": sep,
        "split_part_2": part_heading_and_after,
        "exact_lossless_reconstruction": reconstructed == mixed_unit,
    }


def main():
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        dataset = {ex["id"]: ex for ex in json.load(f)}
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    retriever = PaperRetriever()
    client = ollama.Client(timeout=180.0)

    all_results = {}

    for qid in TARGET_IDS:
        ex = dataset[qid]
        question = ex["question"]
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

            raw_units, trailing = segment_passage_exact(raw_text)
            assert reconstruct_from_units(raw_units, trailing) == raw_text

            annotated = classify_and_annotate_units(raw_units, meta, eid, cid)
            ordered_uids = []
            block_lines = [
                f"[{eid}] (Paper: {meta['paper_id']} | Section: {meta['section']} | Page: {meta['page']})"
            ]
            for item in annotated:
                uid = item["unit_id"]
                unit_map[uid] = item
                ordered_uids.append(uid)
                block_lines.append(f"  {uid}: {item['text']}")
            chunk_units_by_eid[eid] = ordered_uids
            prompt_blocks.append("\n".join(block_lines))
            retrieved_summary.append({
                "eid": eid,
                "chunk_id": cid,
                "section": meta["section"],
                "page": meta["page"],
                "distance": p["distance"],
                "num_units": len(ordered_uids),
            })

        print("Retrieved passages:")
        for rs in retrieved_summary:
            print(f"  [{rs['eid']}] {rs['chunk_id']} ({rs['section']}, p.{rs['page']}, dist={rs['distance']:.4f}, units={rs['num_units']})")

        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"AVAILABLE EVIDENCE UNITS:\n" + "\n\n".join(prompt_blocks) + "\n\n"
            "Select the smallest set of unit IDs that directly answers the question."
        )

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
            all_results[qid] = {"pydantic_status": pydantic_status, "raw_response": raw_content}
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

        # Condition A: directly selected only (window_size=0)
        cond_a = expand_paragraph_aware(valid_ids, unit_map, chunk_units_by_eid, window_size=0)
        # Condition B: paragraph-aware window_1
        cond_b = expand_paragraph_aware(valid_ids, unit_map, chunk_units_by_eid, window_size=1)

        # Verify exact substring & metadata integrity
        for u in cond_a + cond_b:
            src = snapshot[u["chunk_id"]]
            assert u["text"] in src["document"]
            assert u["paper_id"] == src["metadata"]["paper_id"]
            assert u["section"] == src["metadata"]["section"]
            assert u["page"] == src["metadata"]["page"]

        added_ids = [u["unit_id"] for u in cond_b if u["origin"] == "expanded"]

        print(f"Valid selected IDs ({len(valid_ids)}): {valid_ids}")
        print(f"Unknown IDs: {unknown_ids} | Duplicates: {duplicates}")
        print(f"Condition B added ({len(added_ids)}): {added_ids}")
        print("\nCondition B Units:")
        for u in cond_b:
            tag = "[SELECTED]" if u["origin"] == "selected" else "[EXPANDED]"
            print(f"  {tag} {u['unit_id']} ({u['chunk_id']}, {u['section']}, p.{u['page']}): {u['text']}")

        all_results[qid] = {
            "question": question,
            "required_facts": ex["required_facts"],
            "expected_chunks": [ev["chunk_id"] for ev in ex["supporting_evidence"]],
            "retrieved_passages": retrieved_summary,
            "pydantic_status": pydantic_status,
            "raw_response": raw_content,
            "valid_selected_ids": valid_ids,
            "unknown_ids": unknown_ids,
            "duplicate_ids": duplicates,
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
            "exact_source_integrity": True,
        }

    diag = run_mixed_unit_diagnostic(snapshot)
    print("\n" + "=" * 80)
    print("MIXED-UNIT SUBSECTION SPLIT DIAGNOSTIC (chunk_5 / E1.S13)")
    print("=" * 80)
    print(json.dumps(diag, indent=2, ensure_ascii=False))

    out_path = "debug/multi_question_expansion_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "examples": all_results,
                "mixed_unit_diagnostic": diag,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
