"""
Context-Expanded Extractive RAG Experiment (debug/test_context_expansion.py).
Reuses the existing qa_01 selected unit IDs from debug/extractive_selection_result.json
(no live Qwen calls) and evaluates deterministic same-chunk neighboring-sentence
expansion for window sizes 0 (no expansion), 1, and 2.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from debug.test_sentence_evidence_generation import (
    reconstruct_from_units,
    segment_passage_exact,
)


def build_chunk_units(snapshot, chunk_ids_in_order):
    """Segment each chunk deterministically into E{p_idx}.S{u_idx} units."""
    unit_map = {}
    chunk_units_by_eid = {}

    for p_idx, cid in enumerate(chunk_ids_in_order, start=1):
        eid = f"E{p_idx}"
        chunk = snapshot[cid]
        meta = chunk["metadata"]
        raw_text = chunk["document"]

        units, trailing = segment_passage_exact(raw_text)
        assert reconstruct_from_units(units, trailing) == raw_text

        ordered_uids = []
        for u_idx, u in enumerate(units, start=1):
            uid = f"{eid}.S{u_idx}"
            unit_map[uid] = {
                "unit_id": uid,
                "evidence_group": eid,
                "sentence_index": u_idx,
                "text": u["text"],
                "chunk_id": cid,
                "paper_id": meta["paper_id"],
                "section": meta["section"],
                "page": meta["page"],
            }
            ordered_uids.append(uid)
        chunk_units_by_eid[eid] = ordered_uids

    return unit_map, chunk_units_by_eid


def expand_evidence_units(selected_ids, unit_map, chunk_units_by_eid, window_size):
    """
    Expand selected unit IDs by +/- window_size neighboring units within the SAME
    source chunk only. Preserves original document order and deduplicates units.
    Marks each unit's origin as 'selected' or 'expanded'.
    """
    selected_set = set(selected_ids)
    included_set = set()

    for uid in selected_ids:
        if uid not in unit_map:
            continue
        eid = unit_map[uid]["evidence_group"]
        chunk_uids = chunk_units_by_eid[eid]
        pos = chunk_uids.index(uid)
        lo = max(0, pos - window_size)
        hi = min(len(chunk_uids) - 1, pos + window_size)
        for idx in range(lo, hi + 1):
            included_set.add(chunk_uids[idx])

    expanded_units = []
    for eid, chunk_uids in chunk_units_by_eid.items():
        for uid in chunk_uids:
            if uid in included_set:
                info = dict(unit_map[uid])
                info["origin"] = "selected" if uid in selected_set else "expanded"
                expanded_units.append(info)

    return expanded_units


def main():
    with open("debug/extractive_selection_result.json", encoding="utf-8") as f:
        ext_res = json.load(f)

    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    selected_ids = ext_res["valid_selected_ids"]
    # Reconstruct exact top-5 chunk order used in the previous experiment
    # (from test_structured_generation / test_extractive_selection: chunk_5, 7, 18, 8, 9)
    retrieved_chunk_ids = [
        "1706.03762_chunk_5",
        "1706.03762_chunk_7",
        "1706.03762_chunk_18",
        "1706.03762_chunk_8",
        "1706.03762_chunk_9",
    ]

    unit_map, chunk_units_by_eid = build_chunk_units(snapshot, retrieved_chunk_ids)

    print(f"Question ({ext_res['question_id']}): {ext_res['question']}")
    print(f"Reused selected_ids ({len(selected_ids)}): {selected_ids}\n")

    print("=== ALL UNITS IN E1 (1706.03762_chunk_5) FOR REFERENCE ===")
    for uid in chunk_units_by_eid["E1"]:
        print(f"  {uid}: {unit_map[uid]['text']}")

    conditions = {}
    for window in (0, 1, 2):
        expanded = expand_evidence_units(
            selected_ids, unit_map, chunk_units_by_eid, window_size=window
        )

        # Verify exact substring & metadata integrity
        for u in expanded:
            src = snapshot[u["chunk_id"]]
            assert u["text"] in src["document"], f"Substring check failed: {u['unit_id']}"
            assert u["paper_id"] == src["metadata"]["paper_id"]
            assert u["section"] == src["metadata"]["section"]
            assert u["page"] == src["metadata"]["page"]

        n_selected = sum(1 for u in expanded if u["origin"] == "selected")
        n_expanded = sum(1 for u in expanded if u["origin"] == "expanded")

        label = f"window_{window}"
        conditions[label] = {
            "window_size": window,
            "total_units": len(expanded),
            "selected_units_count": n_selected,
            "expansion_added_count": n_expanded,
            "exact_source_integrity": True,
            "unit_ids": [u["unit_id"] for u in expanded],
            "added_unit_ids": [u["unit_id"] for u in expanded if u["origin"] == "expanded"],
            "units": expanded,
        }

        print(f"\n=== CONDITION: {label} (total={len(expanded)}, selected={n_selected}, added={n_expanded}) ===")
        for u in expanded:
            tag = "[SELECTED]" if u["origin"] == "selected" else "[EXPANDED]"
            print(f"  {tag} {u['unit_id']}: {u['text']}")

    out_path = "debug/context_expansion_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "question_id": ext_res["question_id"],
                "question": ext_res["question"],
                "reused_selected_ids": selected_ids,
                "conditions": conditions,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
