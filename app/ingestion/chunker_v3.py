"""
V3 Structure-Aware Paper Chunker (app/ingestion/chunker_v3.py).

Combines PDFParserV3 structured elements (tables, equations, figures, text lines)
with SectionParserV2 hierarchy tracking without modifying V1 or V2 modules:
  - Emits dedicated structured chunks for tables, equations, and figures so
    headers/rows and mathematical formulas are never split by fixed word windows.
  - Preserves PaperChunkerV2 boundary-respecting word-window chunking and exact
    character-offset evidence slices for ordinary prose text.
  - Attaches full provenance metadata (`type`, `paper_id`, `page`, `caption`,
    `extraction_method`, `confidence`, `requires_visual_review`, `source_bbox`).
"""
import copy
import re

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.ingestion.chunker import PaperChunker
from app.ingestion.chunker_v2 import PaperChunkerV2
from app.ingestion.section_parser_v2 import SectionParserV2


class PaperChunkerV3:
    """Structure-preserving chunker paired with PDFParserV3 and SectionParserV2."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ):
        self._text_chunker = PaperChunkerV2(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def create_chunks_from_pages(
        self,
        paper_id: str,
        pages: list[dict],
        section_parser: SectionParserV2 | None = None,
    ) -> list[dict]:
        """
        Convert PDFParserV3 pages into deterministic V3 chunks preserving section
        hierarchy, structured tables/equations/figures, and provenance metadata.
        """
        sp = section_parser if section_parser is not None else SectionParserV2()

        all_chunks: list[dict] = []
        global_idx = 0

        current_section = "front_matter"
        current_subsection: str | None = None
        current_heading: str | None = None
        hierarchy_stack: list[tuple[int, str]] = []
        in_appendix = False
        seen_post_body_section = False

        def _flush_text_buffer(
            buf_lines: list[tuple[str, list[float] | None]],
            page_no: int,
            sec_name: str,
            sub_name: str | None,
            heading_txt: str | None,
            hier: list[str],
            is_app: bool,
        ) -> None:
            nonlocal global_idx
            line_spans: list[tuple[int, int, list[float] | None]] = []
            parts: list[str] = []
            cursor = 0
            for ltxt, lbbox in buf_lines:
                clean_l = ltxt.strip()
                if not clean_l:
                    continue
                if parts:
                    cursor += 1  # space separator
                start_pos = cursor
                parts.append(clean_l)
                cursor += len(clean_l)
                line_spans.append((start_pos, cursor, lbbox))

            raw_content = " ".join(parts)
            if not raw_content:
                return
            window_spans = self._text_chunker.chunk_text_with_offsets(raw_content)
            sec_label = f"{sec_name} > {sub_name}" if sub_name else sec_name
            for local_idx, (ev_text, c_start, c_end) in enumerate(window_spans):
                if len(ev_text.strip()) < 20:
                    continue
                cleaned = PaperChunker.clean_extraction_noise(
                    ev_text, section_name=sec_name
                ).strip()
                contrib_bboxes = [
                    bb
                    for (ls, le, bb) in line_spans
                    if bb is not None and not (le <= c_start or ls >= c_end)
                ]
                union_bb = (
                    [
                        round(min(b[0] for b in contrib_bboxes), 2),
                        round(min(b[1] for b in contrib_bboxes), 2),
                        round(max(b[2] for b in contrib_bboxes), 2),
                        round(max(b[3] for b in contrib_bboxes), 2),
                    ]
                    if contrib_bboxes
                    else None
                )
                all_chunks.append({
                    "chunk_id": f"{paper_id}_v3_chunk_{global_idx}",
                    "type": "text",
                    "paper_id": paper_id,
                    "section": sec_name,
                    "subsection": sub_name,
                    "heading": heading_txt,
                    "hierarchy": list(hier),
                    "is_appendix": is_app,
                    "page": page_no,
                    "chunk_index": local_idx,
                    "buffer_char_start": c_start,
                    "buffer_char_end": c_end,
                    "offset_scope": "section_page_text_buffer",
                    "canonical_char_start": None,
                    "canonical_char_end": None,
                    "caption": None,
                    "caption_markers": self._text_chunker.extract_caption_markers(ev_text),
                    "evidence_text": ev_text,
                    "content": ev_text,
                    "cleaned_text": cleaned,
                    "text": f"Section: {sec_label}\n\n{cleaned}",
                    "extraction_method": "pymupdf_dict_line",
                    "confidence": None,
                    "requires_visual_review": False,
                    "evidence_review_status": "verified",
                    "source_bbox": union_bb,
                    "source_bboxes": contrib_bboxes,
                    "asset_path": None,
                })
                global_idx += 1

        for page in pages:
            page_no = page["page"]
            raw_items = page["content"]

            # Merge split heading lines only among consecutive text items
            merged_items: list[dict] = []
            i = 0
            while i < len(raw_items):
                curr = raw_items[i]
                if (
                    curr.get("type", "text") == "text"
                    and i + 1 < len(raw_items)
                    and raw_items[i + 1].get("type", "text") == "text"
                ):
                    pair = sp._merge_split_heading_items([curr, raw_items[i + 1]])
                    if len(pair) == 1:
                        merged_items.append({**curr, **pair[0], "type": "text"})
                        i += 2
                        continue
                merged_items.append(curr)
                i += 1

            text_buf: list[tuple[str, list[float] | None]] = []

            for item in merged_items:
                itype = item.get("type", "text")
                if itype == "text":
                    detected = sp.detect_section_info(
                        item,
                        allow_lettered_appendix=seen_post_body_section,
                        in_appendix=in_appendix,
                    )
                    if detected:
                        _flush_text_buffer(
                            text_buf,
                            page_no,
                            current_section,
                            current_subsection,
                            current_heading,
                            [h for _, h in hierarchy_stack],
                            in_appendix,
                        )
                        text_buf = []

                        level = detected["level"]
                        heading = detected["heading"]
                        if detected["is_appendix"]:
                            in_appendix = True
                            seen_post_body_section = True
                            current_section = "appendix"
                            current_subsection = detected["subsection"]
                            current_heading = heading
                            if level <= 1:
                                hierarchy_stack = [(1, heading)]
                            else:
                                hierarchy_stack = [
                                    (lvl, h) for (lvl, h) in hierarchy_stack if lvl < level
                                ]
                                if not hierarchy_stack:
                                    hierarchy_stack = [(1, "Appendix")]
                                hierarchy_stack.append((level, heading))
                        elif detected["section"] is not None:
                            in_appendix = False
                            current_section = detected["section"]
                            current_subsection = detected["subsection"]
                            current_heading = heading
                            hierarchy_stack = [(1, heading)]
                            if current_section in sp._POST_BODY_SECTIONS:
                                seen_post_body_section = True
                        else:
                            current_subsection = detected["subsection"]
                            current_heading = heading
                            hierarchy_stack = [
                                (lvl, h) for (lvl, h) in hierarchy_stack if lvl < level
                            ]
                            if not hierarchy_stack:
                                hierarchy_stack = [(1, current_section)]
                            hierarchy_stack.append((level, heading))
                    else:
                        text_buf.append((item["text"], item.get("source_bbox")))
                else:
                    # Flush preceding prose before emitting a structured table/equation/figure chunk
                    _flush_text_buffer(
                        text_buf,
                        page_no,
                        current_section,
                        current_subsection,
                        current_heading,
                        [slug for _, slug in hierarchy_stack],
                        in_appendix,
                    )
                    text_buf = []

                    sec_label = (
                        f"{current_section} > {current_subsection}"
                        if current_subsection
                        else current_section
                    )
                    item_text = item["text"]
                    req_review = bool(item.get("requires_visual_review", False))
                    rev_status = item.get("evidence_review_status") or (
                        "requires_visual_review" if req_review else "verified"
                    )
                    chunk_dict = {
                        "chunk_id": f"{paper_id}_v3_chunk_{global_idx}",
                        "type": itype,
                        "paper_id": paper_id,
                        "section": current_section,
                        "subsection": current_subsection,
                        "heading": current_heading,
                        "hierarchy": [slug for _, slug in hierarchy_stack],
                        "is_appendix": in_appendix,
                        "page": page_no,
                        "chunk_index": 0,
                        "char_start": 0,
                        "char_end": len(item_text),
                        "caption": item.get("caption"),
                        "caption_markers": self._text_chunker.extract_caption_markers(item_text),
                        "evidence_text": item_text,
                        "content": item_text,
                        "cleaned_text": item_text,
                        "text": f"Section: {sec_label}\n\n{item_text}",
                        "extraction_method": item.get("extraction_method"),
                        "confidence": item.get("confidence"),
                        "requires_visual_review": req_review,
                        "evidence_review_status": rev_status,
                        "source_bbox": item.get("source_bbox"),
                        "asset_path": item.get("asset_path"),
                    }
                    if itype == "table":
                        chunk_dict["table_number"] = item.get("table_number")
                        chunk_dict["headers"] = item.get("headers", [])
                        chunk_dict["rows"] = item.get("rows", [])
                        chunk_dict["row_records"] = item.get("row_records", [])
                    elif itype == "equation":
                        chunk_dict["equation_number"] = item.get("equation_number")
                        chunk_dict["latex"] = item.get("latex", "")
                        chunk_dict["raw_text"] = item.get("raw_text", "")
                    elif itype == "figure":
                        chunk_dict["figure_number"] = item.get("figure_number")

                    all_chunks.append(chunk_dict)
                    global_idx += 1

            _flush_text_buffer(
                text_buf,
                page_no,
                current_section,
                current_subsection,
                current_heading,
                [slug for _, slug in hierarchy_stack],
                in_appendix,
            )

        return all_chunks


def mark_chunk_visually_verified(
    chunk: dict,
    verified_content: str | None = None,
    reviewer_note: str | None = None,
    verified_latex: str | None = None,
    verified_headers: list[str] | None = None,
    verified_rows: list[list[str]] | None = None,
    reviewer_id: str | None = None,
    reviewed_source_ref: dict | str | None = None,
) -> dict:
    """
    Explicitly transition a V3 chunk from `requires_visual_review` to
    `visually_verified` after human inspection of the original PDF region.
    Never called automatically during extraction.

    Note on terminology:
      - `verified`: accepted by automated structural extraction checks (NOT human-confirmed).
      - `visually_verified`: confirmed by explicit human visual inspection.

    Uses immutable-first-write semantics (with deep copies) for original
    extracted values and enforces strict consistency between structured fields
    and evidence text. Does not fabricate reviewer identities or timestamps.
    """
    updated = copy.deepcopy(chunk)
    ctype = chunk.get("type", "text")
    sec_label = (
        f"{chunk['section']} > {chunk['subsection']}"
        if chunk.get("subsection")
        else chunk.get("section", "")
    )

    if ctype == "equation" and (verified_content is not None or verified_latex is not None):
        if "original_extracted_content" not in updated:
            updated["original_extracted_content"] = copy.deepcopy(chunk.get("evidence_text"))
        if "original_latex" not in updated:
            updated["original_latex"] = copy.deepcopy(chunk.get("latex"))

        eq_num = chunk.get("equation_number")
        eq_prefix = f"Equation ({eq_num}): " if eq_num else f"Equation (Page {chunk.get('page')}): "
        if verified_latex is not None and verified_content is None:
            new_latex = verified_latex.strip()
            new_content = f"{eq_prefix}{new_latex}"
        elif verified_content is not None and verified_latex is None:
            new_content = verified_content.strip()
            new_latex = (
                new_content[len(eq_prefix):].strip()
                if new_content.startswith(eq_prefix)
                else re.sub(r"^Equation\s*\([^)]*\)\s*:\s*", "", new_content).strip()
            )
        else:
            new_latex = verified_latex.strip()
            new_content = verified_content.strip()
            extracted_from_content = re.sub(
                r"^Equation\s*\([^)]*\)\s*:\s*", "", new_content
            ).strip()
            if re.sub(r"\s+", " ", extracted_from_content) != re.sub(r"\s+", " ", new_latex):
                raise ValueError(
                    "Contradictory verified_latex and verified_content for equation: "
                    f"latex={new_latex!r} vs content={new_content!r}"
                )

        updated["latex"] = new_latex
        updated["raw_text"] = new_latex
        updated["evidence_text"] = new_content
        updated["content"] = new_content
        updated["cleaned_text"] = new_content
        updated["text"] = f"Section: {sec_label}\n\n{new_content}"
    elif ctype == "table" and (
        verified_headers is not None or verified_rows is not None or verified_content is not None
    ):
        if "original_extracted_content" not in updated:
            updated["original_extracted_content"] = copy.deepcopy(chunk.get("evidence_text"))
        if "original_headers" not in updated:
            updated["original_headers"] = copy.deepcopy(chunk.get("headers"))
        if "original_rows" not in updated:
            updated["original_rows"] = copy.deepcopy(chunk.get("rows"))
        if "original_row_records" not in updated:
            updated["original_row_records"] = copy.deepcopy(chunk.get("row_records"))

        if verified_headers is not None and verified_rows is not None:
            n_cols = len(verified_headers)
            if n_cols == 0 or any(len(r) != n_cols for r in verified_rows):
                raise ValueError("Verified table rows must match verified_headers column count.")
            updated["headers"] = copy.deepcopy(verified_headers)
            updated["rows"] = copy.deepcopy(verified_rows)
            updated["row_records"] = [
                {verified_headers[ci]: val for ci, val in enumerate(r)}
                for r in verified_rows
            ]
            cap = chunk.get("caption") or (
                f"Table {chunk['table_number']}" if chunk.get("table_number") else f"Table (Page {chunk.get('page')})"
            )
            canonical_lines = [
                cap,
                "",
                "Columns:",
                " | ".join(verified_headers),
                "",
                "Rows:",
                *(" | ".join(r) for r in verified_rows),
            ]
            canonical_content = "\n".join(canonical_lines)

            if verified_content is not None:
                norm_given = re.sub(r"\s+", " ", verified_content.strip())
                expected_header_line = " | ".join(verified_headers)
                expected_row_lines = [" | ".join(r) for r in verified_rows]
                if (
                    expected_header_line not in verified_content
                    or any(rl not in verified_content for rl in expected_row_lines)
                    or norm_given != re.sub(r"\s+", " ", canonical_content)
                ):
                    raise ValueError(
                        "Contradictory verified_content and verified_headers/verified_rows for table."
                    )
            new_content = canonical_content
            updated["evidence_text"] = new_content
            updated["content"] = new_content
            updated["cleaned_text"] = new_content
            updated["text"] = f"Section: {sec_label}\n\n{new_content}"
        else:
            raise ValueError(
                "Table visual verification with corrected content requires both verified_headers and verified_rows "
                "so structured table fields remain consistent."
            )
    elif verified_content is not None:
        if "original_extracted_content" not in updated:
            updated["original_extracted_content"] = copy.deepcopy(chunk.get("evidence_text"))
        updated["evidence_text"] = verified_content
        updated["content"] = verified_content
        updated["cleaned_text"] = verified_content
        updated["text"] = f"Section: {sec_label}\n\n{verified_content}"

    updated["requires_visual_review"] = False
    updated["evidence_review_status"] = "visually_verified"
    if reviewer_note is not None:
        updated["visual_reviewer_note"] = reviewer_note
    if reviewer_id is not None or reviewer_note is not None or reviewed_source_ref is not None:
        prov = dict(updated.get("visual_review_provenance") or {})
        if reviewer_id is not None:
            prov["reviewer_id"] = reviewer_id
        if reviewer_note is not None:
            prov["reviewer_note"] = reviewer_note
        if reviewed_source_ref is not None:
            prov["reviewed_source_ref"] = copy.deepcopy(reviewed_source_ref)
        updated["visual_review_provenance"] = prov
    return updated
