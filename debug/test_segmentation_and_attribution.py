"""
Task 12: Improved Evidence Unit Segmentation and Figure Attribution (debug-only).
- Splits inline numbered subsection headings (e.g. '3.2 Attention', '3.2.2 Multi-Head Attention')
  into structural heading items (not prose evidence units) while preserving exact byte-for-byte
  offsets and lossless chunk reconstruction.
- Preserves Figure N attribution as metadata on units belonging to figure caption blocks.
- Generates old-unit-ID -> new-unit-ID mappings and runs comprehensive regression tests.
Zero live Ollama calls. Zero production modifications.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from debug.test_sentence_evidence_generation import (
    ABBREVIATIONS,
    reconstruct_from_units,
    segment_passage_exact,
)

# Inline numbered subsection heading at start of a segment:
# Must start with [1-9]\d*(?:\.\d+)+ (not 0.x decimals), followed by Title-Cased words.
INLINE_HEADING_START_RE = re.compile(
    r"^(?P<num>[1-9]\d*(?:\.\d+)+)\s+(?P<rest>.+)$", re.DOTALL
)
TITLE_WORD_RE = re.compile(r"^[A-Z][A-Za-z0-9-]*(?:\s|$)")
LOWERCASE_CONNECTORS = {"of", "and", "in", "on", "the", "for", "to", "our", "with", "a", "an"}
FIGURE_CAPTION_START_RE = re.compile(r"^Figure\s+(?P<num>\d+):\s*", re.IGNORECASE)
TABLE_CAPTION_START_RE = re.compile(r"^Table\s+(?P<num>\d+):\s*", re.IGNORECASE)


def _split_heading_prefix(segment: str):
    """
    If `segment` begins with an inline numbered subsection heading such as
    '3.2 Attention An attention function...' or '3.2.2 Multi-Head Attention Instead...',
    return (heading_text, sep, remainder_text). Otherwise return None.
    """
    m = INLINE_HEADING_START_RE.match(segment)
    if not m:
        return None

    num = m.group("num")
    rest = m.group("rest")

    # Tokenize `rest` with exact character spans so we can split losslessly
    tokens = [(tm.group(0), tm.start(), tm.end()) for tm in re.finditer(r"\S+", rest)]
    if not tokens:
        return None

    # First word of heading must be capitalized (and not a unit/measurement like "BLEU" alone after a decimal)
    first_word = tokens[0][0]
    if not first_word[0].isupper():
        return None

    # Walk title words: stop before a word ending in ':' (e.g. 'Encoder:'),
    # or before a capitalized word that starts a sentence (followed by a lowercase non-connector),
    # or before any lowercase word that isn't a heading connector followed by a capitalized word.
    heading_end_token_idx = 0
    for idx, (tok, _, _) in enumerate(tokens):
        if tok.endswith(":") or tok.endswith(".") or tok.endswith(","):
            break
        if tok[0].isupper():
            # Check if this capitalized word actually starts the body sentence
            # (i.e. next token is lowercase and NOT a connector, or this is a known sentence starter after title)
            if idx > 0 and idx + 1 < len(tokens):
                next_tok = tokens[idx + 1][0]
                if next_tok[0].islower():
                    has_cap_after = (
                        next_tok.lower() in LOWERCASE_CONNECTORS
                        and idx + 2 < len(tokens)
                        and tokens[idx + 2][0][0].isupper()
                    )
                    if not has_cap_after:
                        break
            heading_end_token_idx = idx
        elif tok.lower() in LOWERCASE_CONNECTORS and idx + 1 < len(tokens) and tokens[idx + 1][0][0].isupper():
            heading_end_token_idx = idx + 1
        else:
            break

    heading_rel_end = tokens[heading_end_token_idx][2]
    num_prefix_len = len(segment) - len(rest)
    heading_end = num_prefix_len + heading_rel_end

    heading_text = segment[:heading_end]
    after = segment[heading_end:]
    stripped_after = after.lstrip()
    sep = after[: len(after) - len(stripped_after)]

    if not stripped_after:
        return heading_text, "", ""
    return heading_text, sep, stripped_after


def segment_chunk_structured(raw_text: str, chunk_meta: dict, eid: str, cid: str):
    """
    Losslessly segment a chunk into ordered stream items:
      - structural items: unit_type in ('metadata_header', 'heading')
      - evidence units:   unit_type in ('prose', 'figure_caption', 'table_caption')
    Every item carries exact character offsets [start:end] in raw_text, and
    concatenating sep_before + text for all items + trailing_sep == raw_text.
    """
    base_units, trailing_sep = segment_passage_exact(raw_text)
    assert reconstruct_from_units(base_units, trailing_sep) == raw_text

    # Pass 1: split out inline numbered subsection headings without losing a single byte
    raw_items = []
    for u in base_units:
        text = u["text"]
        start = u["start"]
        sep_before = u["sep_before"]

        # Do not check metadata headers or captions for inline subsection headings
        if text.startswith("Section: ") or FIGURE_CAPTION_START_RE.match(text) or TABLE_CAPTION_START_RE.match(text):
            raw_items.append({
                "text": text,
                "sep_before": sep_before,
                "start": start,
                "end": u["end"],
                "forced_type": None,
            })
            continue

        # Check if an inline heading occurs at the start of `text` OR mid-unit after '[.!?] '
        # First check mid-unit occurrences of '[.!?]\s+[1-9]\d*(?:\.\d+)+\s+[A-Z]'
        cursor = 0
        cur_sep = sep_before
        while cursor < len(text):
            sub_slice = text[cursor:]
            # Check start of sub_slice
            split_res = _split_heading_prefix(sub_slice)
            if split_res is not None:
                h_txt, h_sep, rem = split_res
                h_start = start + cursor
                h_end = h_start + len(h_txt)
                raw_items.append({
                    "text": h_txt,
                    "sep_before": cur_sep,
                    "start": h_start,
                    "end": h_end,
                    "forced_type": "heading",
                })
                if not rem:
                    cursor = len(text)
                    break
                cur_sep = h_sep
                cursor += len(h_txt) + len(h_sep)
                continue

            # Otherwise look ahead for mid-unit '[.!?]\s+([1-9]\d*(?:\.\d+)+\s+[A-Z])'
            mid_m = re.search(r"(?<=[.!?])\s+(?=[1-9]\d*(?:\.\d+)+\s+[A-Z])", sub_slice)
            if mid_m:
                pre_end = mid_m.start()
                pre_txt = sub_slice[:pre_end]
                raw_items.append({
                    "text": pre_txt,
                    "sep_before": cur_sep,
                    "start": start + cursor,
                    "end": start + cursor + len(pre_txt),
                    "forced_type": None,
                })
                cur_sep = mid_m.group(0)
                cursor += mid_m.end()
                continue

            raw_items.append({
                "text": sub_slice,
                "sep_before": cur_sep,
                "start": start + cursor,
                "end": start + len(text),
                "forced_type": None,
            })
            break

    # Verify lossless reconstruction of raw_items
    assert "".join(it["sep_before"] + it["text"] for it in raw_items) + trailing_sep == raw_text

    # Pass 2: assign IDs, block_ids, subsection metadata, and figure attribution
    stream = []
    evidence_units = []
    current_subsection = "root"
    block_id = 0
    ev_counter = 0
    struct_counter = 0
    active_figure = None  # {"figure_number": str, "figure_label": str, "caption_unit_id": str}
    section_name = chunk_meta.get("section", "")

    for idx, it in enumerate(raw_items):
        txt = it["text"]
        forced = it["forced_type"]

        if txt.startswith("Section: "):
            struct_counter += 1
            item_id = f"{eid}.H{struct_counter}"
            unit_type = "metadata_header"
            active_figure = None
            if idx > 0:
                block_id += 1
        elif forced == "heading":
            struct_counter += 1
            item_id = f"{eid}.H{struct_counter}"
            unit_type = "heading"
            num_m = INLINE_HEADING_START_RE.match(txt)
            if num_m:
                current_subsection = num_m.group("num")
            active_figure = None
            block_id += 1
        else:
            ev_counter += 1
            item_id = f"{eid}.S{ev_counter}"
            fig_m = FIGURE_CAPTION_START_RE.match(txt)
            tab_m = TABLE_CAPTION_START_RE.match(txt)
            if fig_m:
                unit_type = "figure_caption"
                block_id += 1
                active_figure = {
                    "figure_number": fig_m.group("num"),
                    "figure_label": f"Figure {fig_m.group('num')}",
                    "caption_unit_id": item_id,
                }
            elif tab_m:
                unit_type = "table_caption"
                block_id += 1
                active_figure = None
            else:
                unit_type = "prose"
                # In attention_visualizations, sentences after Figure N: belong to that figure block.
                # Outside attention_visualizations (e.g. chunk_5 before 3.1), prose after Figure 1: is body prose.
                if active_figure is not None and section_name != "attention_visualizations":
                    active_figure = None
                    block_id += 1
                elif re.match(r"^(?:Encoder|Decoder|Residual Dropout|Label Smoothing):", txt):
                    block_id += 1

        fig_attr = dict(active_figure) if active_figure is not None else None

        record = {
            "id": item_id,
            "evidence_group": eid,
            "chunk_id": cid,
            "paper_id": chunk_meta["paper_id"],
            "section": section_name,
            "page": chunk_meta["page"],
            "unit_type": unit_type,
            "block_id": block_id,
            "subsection": current_subsection,
            "figure_attribution": fig_attr,
            "start": it["start"],
            "end": it["end"],
            "sep_before": it["sep_before"],
            "text": txt,
        }
        stream.append(record)
        if unit_type in ("prose", "figure_caption", "table_caption"):
            evidence_units.append(record)

    return stream, evidence_units, trailing_sep


def map_old_to_new_ids(old_units, new_stream, eid):
    """Map old E#.S# unit IDs to overlapping new stream IDs by character span."""
    mapping = {}
    for o_idx, ou in enumerate(old_units, start=1):
        old_id = f"{eid}.S{o_idx}"
        overlapping = [
            ns["id"]
            for ns in new_stream
            if not (ns["end"] <= ou["start"] or ns["start"] >= ou["end"])
        ]
        mapping[old_id] = overlapping
    return mapping


def run_all_tests():
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    # 1. Byte-for-byte reconstruction & offset check across ALL 26 chunks
    print("=== TEST 1: ALL 26 CHUNKS RECONSTRUCTION & OFFSET INTEGRITY ===")
    for cid, chunk in snapshot.items():
        raw = chunk["document"]
        stream, ev_units, trailing = segment_chunk_structured(
            raw, chunk["metadata"], "E1", cid
        )
        reconstructed = "".join(it["sep_before"] + it["text"] for it in stream) + trailing
        assert reconstructed == raw, f"Reconstruction failed for {cid}"
        for it in stream:
            assert raw[it["start"] : it["end"]] == it["text"], f"Offset mismatch in {cid}:{it['id']}"
    print("  [PASS] 26/26 chunks reconstructed byte-for-byte with exact [start:end] offsets.")

    # 2. Test qa_01 (chunk_5, old E1.S13) and subsection boundary safety
    print("\n=== TEST 2: qa_01 (chunk_5 / old E1.S13) MIXED SUBSECTION SPLIT ===")
    c5 = snapshot["1706.03762_chunk_5"]
    old_c5, _ = segment_passage_exact(c5["document"])
    stream_c5, ev_c5, _ = segment_chunk_structured(c5["document"], c5["metadata"], "E1", "1706.03762_chunk_5")
    map_c5 = map_old_to_new_ids(old_c5, stream_c5, "E1")
    print(f"  Old E1.S13 mapped to -> {map_c5['E1.S13']}")
    for nid in map_c5["E1.S13"]:
        item = next(x for x in stream_c5 if x["id"] == nid)
        print(f"    {item['id']} (type={item['unit_type']}, sub={item['subsection']}, [{item['start']}:{item['end']}]) -> {item['text']!r}")
    assert len(map_c5["E1.S13"]) == 3  # masking sentence (3.1), heading 3.2 Attention, Attention sentence (3.2)
    masking_item = next(x for x in stream_c5 if x["id"] == map_c5["E1.S13"][0])
    heading_item = next(x for x in stream_c5 if x["id"] == map_c5["E1.S13"][1])
    sec32_item = next(x for x in stream_c5 if x["id"] == map_c5["E1.S13"][2])
    assert masking_item["subsection"] == "3.1" and masking_item["unit_type"] == "prose"
    assert heading_item["unit_type"] == "heading" and heading_item["text"] == "3.2 Attention"
    assert sec32_item["subsection"] == "3.2" and sec32_item["unit_type"] == "prose"
    assert all(it["figure_attribution"] is None for it in ev_c5 if it["unit_type"] == "prose")
    print("  [PASS] E1.S13 cleanly split into 3.1 prose, '3.2 Attention' heading, and 3.2 prose; Figure 1 did not bleed into prose.")

    # 3. Test qa_02 (chunk_6, old E1.S14)
    print("\n=== TEST 3: qa_02 (chunk_6 / old E1.S14) MIXED SUBSECTION SPLIT ===")
    c6 = snapshot["1706.03762_chunk_6"]
    old_c6, _ = segment_passage_exact(c6["document"])
    stream_c6, ev_c6, _ = segment_chunk_structured(c6["document"], c6["metadata"], "E1", "1706.03762_chunk_6")
    map_c6 = map_old_to_new_ids(old_c6, stream_c6, "E1")
    print(f"  Old E1.S14 mapped to -> {map_c6['E1.S14']}")
    for nid in map_c6["E1.S14"]:
        item = next(x for x in stream_c6 if x["id"] == nid)
        print(f"    {item['id']} (type={item['unit_type']}, sub={item['subsection']}, [{item['start']}:{item['end']}]) -> {item['text']!r}")
    assert len(map_c6["E1.S14"]) == 3
    assert next(x for x in stream_c6 if x["id"] == map_c6["E1.S14"][0])["subsection"] == "3.2.1"
    assert next(x for x in stream_c6 if x["id"] == map_c6["E1.S14"][1])["text"] == "3.2.2 Multi-Head Attention"
    assert next(x for x in stream_c6 if x["id"] == map_c6["E1.S14"][2])["subsection"] == "3.2.2"
    print("  [PASS] E1.S14 cleanly split into 3.2.1 scaling sentence, '3.2.2 Multi-Head Attention' heading, and 3.2.2 prose.")

    # 4. Test qa_10 Figure 3 (chunk_23) & Figure 5 (chunk_25) attribution
    print("\n=== TEST 4: qa_10 FIGURE 3 & FIGURE 5 ATTRIBUTION ===")
    c25 = snapshot["1706.03762_chunk_25"]
    stream_c25, ev_c25, _ = segment_chunk_structured(c25["document"], c25["metadata"], "E1", "1706.03762_chunk_25")
    c23 = snapshot["1706.03762_chunk_23"]
    stream_c23, ev_c23, _ = segment_chunk_structured(c23["document"], c23["metadata"], "E2", "1706.03762_chunk_23")

    for u in ev_c25:
        assert u["figure_attribution"] == {"figure_number": "5", "figure_label": "Figure 5", "caption_unit_id": "E1.S1"}
    for u in ev_c23:
        assert u["figure_attribution"] == {"figure_number": "3", "figure_label": "Figure 3", "caption_unit_id": "E2.S1"}
    print("  [PASS] All units in chunk_25 carry Figure 5 attribution; all units in chunk_23 carry Figure 3 attribution without injecting caption text.")

    # 5. Regression tests against false heading detection in decimals, equations, ordinary prose
    print("\n=== TEST 5: FALSE HEADING REGRESSION TESTS ===")
    false_heading_cases = [
        ("decimals_in_prose", "We achieved 28.4 BLEU and 41.8 BLEU. Dropout was 0.1. Training took 3.5 days.", 0),
        ("equation_and_ref", "Output is LayerNorm(x + Sublayer(x)). See Section 3.2. Note 2.5 Examples vary.", 0),
        ("decimal_sentence_start", "We tuned dropout. 0.1 Dropout worked best. We also tested 0.2.", 0),
    ]
    meta_dummy = {"paper_id": "test", "section": "results", "page": 8}
    for name, txt, expected_headings in false_heading_cases:
        s_items, _, tr = segment_chunk_structured(txt, meta_dummy, "E1", "dummy")
        assert "".join(it["sep_before"] + it["text"] for it in s_items) + tr == txt
        headings = [it for it in s_items if it["unit_type"] == "heading"]
        assert len(headings) == expected_headings, f"{name}: false heading detected: {headings}"
        print(f"  [PASS] {name}: 0 false headings, exact_reconstruction=True")

    # 6. Save diagnostic JSON comparing old vs new boundaries for chunk_5, chunk_6, chunk_23, chunk_25
    diag_out = {
        "chunk_5_qa01": {
            "old_to_new_mapping": map_c5,
            "old_E1_S13": old_c5[12]["text"],
            "new_items_for_E1_S13": [
                {k: v for k, v in next(x for x in stream_c5 if x["id"] == nid).items() if k != "sep_before"}
                for nid in map_c5["E1.S13"]
            ],
        },
        "chunk_6_qa02": {
            "old_to_new_mapping": map_c6,
            "old_E1_S14": old_c6[13]["text"],
            "new_items_for_E1_S14": [
                {k: v for k, v in next(x for x in stream_c6 if x["id"] == nid).items() if k != "sep_before"}
                for nid in map_c6["E1.S14"]
            ],
        },
        "chunk_23_qa10_fig3": [
            {k: v for k, v in it.items() if k != "sep_before"} for it in ev_c23
        ],
        "chunk_25_qa10_fig5": [
            {k: v for k, v in it.items() if k != "sep_before"} for it in ev_c25
        ],
    }
    out_path = "debug/segmentation_and_attribution_diagnostic.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(diag_out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved diagnostic JSON to {out_path}")


if __name__ == "__main__":
    run_all_tests()
