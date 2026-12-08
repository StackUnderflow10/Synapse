"""
Paragraph-Aware Context Expansion Prototype (debug/test_paragraph_context_expansion.py).
Refines window_1 expansion by respecting paragraph/block boundaries, subsection
boundaries (e.g. 3.1 vs 3.2), and excluding standalone metadata headers and
figure/table captions unless directly selected. Zero live Qwen calls.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from debug.test_context_expansion import expand_evidence_units
from debug.test_sentence_evidence_generation import (
    reconstruct_from_units,
    segment_passage_exact,
)

CAPTION_RE = re.compile(r"^(?:Figure|Table)\s+\d+:", re.IGNORECASE)
PARAGRAPH_START_RE = re.compile(r"^(?:Encoder|Decoder|Residual Dropout|Label Smoothing):")
SUBSECTION_RE = re.compile(r"\b(\d+(?:\.\d+)+)\s+[A-Z][A-Za-z-]+")


def classify_and_annotate_units(raw_units, chunk_meta, eid, cid):
    """
    Annotate lossless segmented units with structural metadata:
    - unit_type: 'metadata_header' | 'caption' | 'prose'
    - block_id: integer paragraph/block identifier within the chunk
    - subsection: detected subsection number (e.g. '3.1') or 'root'
    - introduces_subsection: subsection number introduced mid-unit if any
    """
    annotated = []
    block_id = 0
    current_subsection = "root"
    prev_type = None

    for u_idx, u in enumerate(raw_units, start=1):
        txt = u["text"]
        uid = f"{eid}.S{u_idx}"

        if txt.startswith("Section: "):
            unit_type = "metadata_header"
            if u_idx > 1:
                block_id += 1
        elif CAPTION_RE.match(txt):
            unit_type = "caption"
            if u_idx > 1:
                block_id += 1
        else:
            unit_type = "prose"
            if prev_type in ("metadata_header", "caption"):
                block_id += 1
            elif PARAGRAPH_START_RE.match(txt) and u_idx > 1:
                block_id += 1
            elif "\n\n" in u["sep_before"] and u_idx > 1:
                block_id += 1

        # Detect subsection markers appearing at start or mid-sentence
        sub_matches = SUBSECTION_RE.findall(txt)
        introduces_subsection = None
        if sub_matches:
            # If the unit begins with the subsection or transitions mid-unit
            first_sub = sub_matches[0]
            if txt.startswith(first_sub):
                if current_subsection != first_sub and u_idx > 1:
                    block_id += 1
                current_subsection = first_sub
            else:
                # Unit started in previous subsection and introduces a new one mid-unit
                # e.g. "... positions less than i. 3.2 Attention ..."
                if current_subsection != "root" and sub_matches[-1] != current_subsection:
                    introduces_subsection = sub_matches[-1]
                elif current_subsection == "root":
                    current_subsection = sub_matches[-1]

        annotated.append({
            "unit_id": uid,
            "evidence_group": eid,
            "sentence_index": u_idx,
            "text": txt,
            "sep_before": u["sep_before"],
            "start": u["start"],
            "end": u["end"],
            "chunk_id": cid,
            "paper_id": chunk_meta["paper_id"],
            "section": chunk_meta["section"],
            "page": chunk_meta["page"],
            "unit_type": unit_type,
            "block_id": block_id,
            "subsection": current_subsection,
            "introduces_subsection": introduces_subsection,
        })

        if introduces_subsection is not None:
            current_subsection = introduces_subsection
            block_id += 1

        prev_type = unit_type

    return annotated


def build_annotated_chunk_units(snapshot, chunk_ids_in_order):
    unit_map = {}
    chunk_units_by_eid = {}

    for p_idx, cid in enumerate(chunk_ids_in_order, start=1):
        eid = f"E{p_idx}"
        chunk = snapshot[cid]
        raw_text = chunk["document"]

        raw_units, trailing = segment_passage_exact(raw_text)
        assert reconstruct_from_units(raw_units, trailing) == raw_text

        annotated = classify_and_annotate_units(raw_units, chunk["metadata"], eid, cid)
        ordered_uids = []
        for item in annotated:
            uid = item["unit_id"]
            unit_map[uid] = item
            ordered_uids.append(uid)
        chunk_units_by_eid[eid] = ordered_uids

    return unit_map, chunk_units_by_eid


def expand_paragraph_aware(selected_ids, unit_map, chunk_units_by_eid, window_size=1):
    """
    Expand selected units by at most +/- window_size within the SAME chunk,
    SAME block_id, and SAME subsection, never pulling in metadata_header,
    caption, or subsection-crossing units unless directly selected.
    """
    selected_set = set(selected_ids)
    included_set = set(uid for uid in selected_ids if uid in unit_map)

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

            # Never expand into metadata headers or captions
            if cand["unit_type"] in ("metadata_header", "caption"):
                continue
            # Expand only within the same paragraph/block and same subsection
            if cand["block_id"] != anchor["block_id"]:
                continue
            if cand["subsection"] != anchor["subsection"]:
                continue
            # Never expand into a unit that crosses into a new subsection (e.g. 3.2)
            if cand["introduces_subsection"] is not None:
                continue

            included_set.add(cand_uid)

    result = []
    for eid, chunk_uids in chunk_units_by_eid.items():
        for uid in chunk_uids:
            if uid in included_set:
                info = {
                    k: v
                    for k, v in unit_map[uid].items()
                    if k not in ("sep_before", "start", "end")
                }
                info["origin"] = "selected" if uid in selected_set else "expanded"
                result.append(info)
    return result


def run_unit_tests():
    print("=== PARAGRAPH-AWARE EXPANSION UNIT TESTS ===")

    # 1. Paragraph boundaries + section-heading boundaries + figure captions + reconstruction
    sample = (
        "Section: model_architecture\n\n"
        "Figure 1: Model diagram. "
        "Encoder: The encoder has 6 layers. Each layer has two sub-layers. "
        "Decoder: The decoder has 6 layers. We modify self-attention. "
        "This masking prevents future attention. 3.2 Attention An attention function maps queries."
    )
    raw_units, trailing = segment_passage_exact(sample)
    assert reconstruct_from_units(raw_units, trailing) == sample
    meta = {"paper_id": "test", "section": "model_architecture", "page": 3}
    annotated = classify_and_annotate_units(raw_units, meta, "E1", "test_chunk")
    umap = {u["unit_id"]: u for u in annotated}
    c_uids = {"E1": [u["unit_id"] for u in annotated]}

    # Select only "Decoder: The decoder has 6 layers." (E1.S5) -> should expand to E1.S6 ("We modify..."),
    # NOT to E1.S4 ("Each layer..." in Encoder block) and NOT to E1.S7 (crosses into 3.2 Attention)
    exp = expand_paragraph_aware(["E1.S5"], umap, c_uids, window_size=1)
    exp_ids = [u["unit_id"] for u in exp]
    assert exp_ids == ["E1.S5", "E1.S6"], f"Expected ['E1.S5', 'E1.S6'], got {exp_ids}"
    print("  [PASS] paragraph_and_subsection_boundary: isolated Decoder block, blocked Encoder & 3.2")

    # 2. Figure caption exclusion unless directly selected
    exp_enc = expand_paragraph_aware(["E1.S3"], umap, c_uids, window_size=1)
    exp_enc_ids = [u["unit_id"] for u in exp_enc]
    assert "E1.S2" not in exp_enc_ids, "Figure caption should not be added by expansion"
    exp_cap = expand_paragraph_aware(["E1.S2"], umap, c_uids, window_size=1)
    assert [u["unit_id"] for u in exp_cap] == ["E1.S2"], "Directly selected caption must be kept"
    print("  [PASS] figure_caption_handling: skipped in expansion, kept when directly selected")

    # 3. Equations preservation & exact reconstruction
    eq_sample = "Output is LayerNorm(x + Sublayer(x)). PE(pos,2i) = sin(pos/10000^(2i/dmodel))."
    eq_units, eq_trailing = segment_passage_exact(eq_sample)
    assert reconstruct_from_units(eq_units, eq_trailing) == eq_sample
    print("  [PASS] equations_and_exact_reconstruction: lossless=True")


def main():
    run_unit_tests()

    with open("debug/extractive_selection_result.json", encoding="utf-8") as f:
        ext_res = json.load(f)
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    selected_ids = ext_res["valid_selected_ids"]
    retrieved_chunk_ids = [
        "1706.03762_chunk_5",
        "1706.03762_chunk_7",
        "1706.03762_chunk_18",
        "1706.03762_chunk_8",
        "1706.03762_chunk_9",
    ]

    unit_map, chunk_units_by_eid = build_annotated_chunk_units(snapshot, retrieved_chunk_ids)

    print("\n=== E1 (1706.03762_chunk_5) STRUCTURAL ANNOTATIONS ===")
    for uid in chunk_units_by_eid["E1"]:
        u = unit_map[uid]
        print(
            f"  {uid}: type={u['unit_type']:<15} block={u['block_id']} "
            f"sub={u['subsection']:<4} intro={str(u['introduces_subsection']):<4} | {u['text'][:70]}"
        )

    # Compare 3 conditions: window_0, naive_window_1, paragraph_aware_window_1
    cond_w0 = expand_evidence_units(selected_ids, unit_map, chunk_units_by_eid, window_size=0)
    cond_w1_naive = expand_evidence_units(selected_ids, unit_map, chunk_units_by_eid, window_size=1)
    cond_w1_para = expand_paragraph_aware(selected_ids, unit_map, chunk_units_by_eid, window_size=1)

    results = {}
    for name, units in [
        ("window_0", cond_w0),
        ("naive_window_1", cond_w1_naive),
        ("paragraph_aware_window_1", cond_w1_para),
    ]:
        for u in units:
            src = snapshot[u["chunk_id"]]
            assert u["text"] in src["document"]
            assert u["paper_id"] == src["metadata"]["paper_id"]
            assert u["section"] == src["metadata"]["section"]
            assert u["page"] == src["metadata"]["page"]

        n_sel = sum(1 for u in units if u["origin"] == "selected")
        n_exp = sum(1 for u in units if u["origin"] == "expanded")
        results[name] = {
            "total_units": len(units),
            "selected_count": n_sel,
            "expanded_count": n_exp,
            "unit_ids": [u["unit_id"] for u in units],
            "added_unit_ids": [u["unit_id"] for u in units if u["origin"] == "expanded"],
            "exact_source_integrity": True,
            "units": [
                {
                    "unit_id": u["unit_id"],
                    "origin": u["origin"],
                    "chunk_id": u["chunk_id"],
                    "paper_id": u["paper_id"],
                    "section": u["section"],
                    "page": u["page"],
                    "text": u["text"],
                }
                for u in units
            ],
        }
        print(
            f"\n=== {name} (total={len(units)}, selected={n_sel}, added={n_exp}) ==="
        )
        print(f"  unit_ids: {results[name]['unit_ids']}")
        print(f"  added:    {results[name]['added_unit_ids']}")

    out_path = "debug/paragraph_context_expansion_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "question_id": ext_res["question_id"],
                "question": ext_res["question"],
                "reused_selected_ids": selected_ids,
                "conditions": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
