"""
Human Mapping Review Package Builder (debug/build_mapping_review_package.py).

Generates `human_mapping_review_queue.csv` and visual inspection PNGs (full page
and bounding-box crops) for high-risk gold-span mappings without ever setting
`visually_verified` or fabricating human reviewer fields.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pymupdf


def _priority_key(rec: dict[str, Any]) -> tuple[int, str, str]:
    if rec["question_id"] == "2305.13062_q06":
        return (0, rec["paper_id"], rec["span_id"])
    if rec.get("ambiguous"):
        return (1, rec["paper_id"], rec["span_id"])
    if rec.get("requires_visual_review"):
        return (2, rec["paper_id"], rec["span_id"])
    return (3, rec["paper_id"], rec["span_id"])


def is_high_risk_canonical_span(rec: dict[str, Any]) -> bool:
    mm = rec.get("v3_1_mapping_method", "")
    return bool(
        rec.get("ambiguous")
        or rec.get("requires_visual_review")
        or mm.endswith(":unmapped")
        or "table_grid_page_match" in mm
        or "equation_number_page_match" in mm
        or "figure_caption_page_match" in mm
        or "cross_element" in mm
    )


def build_mapping_review_package(
    canonical_records: list[dict[str, Any]],
    questions_by_id: dict[str, dict[str, Any]],
    pdf_paths_by_paper: dict[str, Path],
    chunk_lookup: dict[str, dict[str, Any]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """
    Create `human_mapping_review_queue.csv` and render page/bbox PNGs under
    `out_dir / "visual_review_assets"` for all high-risk spans.
    """
    assets_dir = out_dir / "visual_review_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    high_risk = [r for r in canonical_records if is_high_risk_canonical_span(r)]
    high_risk.sort(key=_priority_key)

    rendered_pages: dict[tuple[str, int], str] = {}
    rows: list[dict[str, Any]] = []

    docs: dict[str, pymupdf.Document] = {}
    try:
        for rec in high_risk:
            pid = rec["paper_id"]
            page_num = rec.get("page")
            if pid not in docs and pid in pdf_paths_by_paper:
                docs[pid] = pymupdf.open(str(pdf_paths_by_paper[pid]))

            full_page_rel = ""
            crop_rel = ""

            v3_1_cids = rec["v3_1_structured_chunk_ids"] or rec["v3_1_prose_chunk_ids"]
            primary_chunk = chunk_lookup.get(v3_1_cids[0]) if v3_1_cids else None
            bbox = primary_chunk.get("source_bbox") if primary_chunk else None
            ext_method = primary_chunk.get("extraction_method", "") if primary_chunk else ""
            existing_crop = primary_chunk.get("asset_path") if primary_chunk else None

            if pid in docs and isinstance(page_num, int) and 1 <= page_num <= len(docs[pid]):
                page_key = (pid, page_num)
                if page_key not in rendered_pages:
                    page_obj = docs[pid][page_num - 1]
                    pix = page_obj.get_pixmap(dpi=150)
                    page_fname = f"{pid}_page_{page_num}.png"
                    pix.save(str(assets_dir / page_fname))
                    rendered_pages[page_key] = f"visual_review_assets/{page_fname}"
                full_page_rel = rendered_pages[page_key]

                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    page_obj = docs[pid][page_num - 1]
                    rect = pymupdf.Rect(bbox) + (-6, -6, 6, 6)
                    rect = rect & page_obj.rect
                    if not rect.is_empty:
                        cpix = page_obj.get_pixmap(dpi=180, clip=rect)
                        safe_sid = rec["span_id"].replace(":", "_")
                        crop_fname = f"{safe_sid}_crop.png"
                        cpix.save(str(assets_dir / crop_fname))
                        crop_rel = f"visual_review_assets/{crop_fname}"
            if not crop_rel and existing_crop:
                crop_rel = str(existing_crop)

            v2_preview = ""
            if rec["v2_chunk_ids"]:
                v2c = chunk_lookup.get(rec["v2_chunk_ids"][0])
                if v2c:
                    v2_preview = (v2c.get("evidence_text") or "")[:350]
            struct_preview = ""
            if rec["v3_1_structured_chunk_ids"]:
                sc = chunk_lookup.get(rec["v3_1_structured_chunk_ids"][0])
                if sc:
                    struct_preview = (sc.get("evidence_text") or "")[:350]

            rows.append({
                "span_id": rec["span_id"],
                "question_id": rec["question_id"],
                "paper_id": pid,
                "question_text": questions_by_id[rec["question_id"]]["question"],
                "original_gold_quote": rec["quote"],
                "gold_role": rec["gold_role"],
                "page": page_num or "",
                "evidence_type": rec["evidence_type"],
                "v2_candidate_chunk_ids": "|".join(rec["v2_chunk_ids"]),
                "v3_1_candidate_chunk_ids": "|".join(v3_1_cids),
                "extraction_method": ext_method,
                "review_requirement": rec["requires_visual_review"],
                "mapping_ambiguity": rec["ambiguous"],
                "source_bbox": str(bbox) if bbox else "",
                "full_page_image_path": full_page_rel,
                "crop_image_path": crop_rel,
                "extracted_text_preview": v2_preview,
                "structured_extraction_preview": struct_preview,
                "proposed_mapping": rec["mapping_method"],
                # Blank human-review fields (never auto-populated)
                "human_approved_mapping": "",
                "human_evidence_type_correction": "",
                "human_decision_category": "",
                "human_corrected_content": "",
                "reviewer_identity": "",
                "reviewer_notes": "",
                "human_review_status": "",
            })
    finally:
        for d in docs.values():
            d.close()

    if rows:
        with open(out_dir / "human_mapping_review_queue.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    return rows
