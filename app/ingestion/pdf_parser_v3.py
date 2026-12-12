"""
V3 Structure-Preserving PDF Evidence Parser (app/ingestion/pdf_parser_v3.py).

Improves upon PDFParser (V1) without modifying V1/V2 production or benchmark paths:
  - Extracts tables structurally via PyMuPDF `find_tables()` + per-cell bbox text
    extraction, associating captions and preserving column-to-value relationships.
  - Reconstructs display mathematical equations from TeX/math font spans and
    2D bounding-box geometry (summation limits, subscripts, superscripts, signs,
    equation numbers) into LaTeX while flagging ambiguous layouts for visual review.
  - Preserves figure captions, numbers, page references, and visual-review flags,
    with optional PNG crop export for tables, equations, and figures.
  - Preserves full provenance metadata (`page`, `source_bbox`, `extraction_method`,
    `confidence`, `requires_visual_review`).
"""
import re
import unicodedata
from pathlib import Path

import pymupdf

_TABLE_CAPTION_RE = re.compile(r"^\s*Table\s+(\d+)\s*[:.]\s*(.+)$", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(r"^\s*Figure\s+(\d+)\s*[:.]\s*(.+)$", re.IGNORECASE)
_EQ_NUM_RE = re.compile(r"^\((\d+(?:\.\d+)?)\)$")
_MATH_FONT_PREFIXES = ("CMEX", "CMMI", "CMSY", "MSAM", "MSBM", "CMTI", "Symbol", "MT")

_CMEX_OPERATOR_MAP = {
    "X": r"\sum",
    "P": r"\prod",
    "Z": r"\int",
    "Q": r"\coprod",
    "T": r"\bigcap",
    "S": r"\bigcup",
}

_CMSY_MAP = {
    "\x00": "-",
    "-": "-",
    "\x01": r"\cdot",
    "\x02": r"\times",
    "\x03": "*",
    "\x04": r"\div",
    "\x14": r"\le",
    "\x15": r"\ge",
    "\x18": r"\sim",
    "\x19": r"\approx",
    "\x20": r"\leftarrow",
    "\x21": r"\rightarrow",
    "1": r"\infty",
    "2": r"\in",
    "3": r"\notin",
}

_MATH_WORD_FUNCTIONS = frozenset({
    "log", "ln", "exp", "sin", "cos", "tan", "min", "max", "arg", "lim", "sup", "inf",
})


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 2.0) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 - pad or bx1 < ax0 - pad or ay1 < by0 - pad or by1 < ay0 - pad)


def _union_bbox(bboxes: list[tuple[float, float, float, float]]) -> list[float]:
    return [
        round(min(b[0] for b in bboxes), 2),
        round(min(b[1] for b in bboxes), 2),
        round(max(b[2] for b in bboxes), 2),
        round(max(b[3] for b in bboxes), 2),
    ]


def _is_math_font(font_name: str) -> bool:
    return any(font_name.startswith(prefix) for prefix in _MATH_FONT_PREFIXES)


def _save_region_crop(page: pymupdf.Page, bbox: list[float], out_path: Path, dpi: int = 150) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rect = pymupdf.Rect(bbox[0] - 4, bbox[1] - 4, bbox[2] + 4, bbox[3] + 4)
    pix = page.get_pixmap(clip=rect, dpi=dpi)
    pix.save(str(out_path))
    return str(out_path).replace("\\", "/")


class PDFParserV3:
    """Structure-aware PDF parser preserving tables, equations, figures, and provenance."""

    def _extract_cell_text(self, page: pymupdf.Page, cell_bbox: tuple[float, float, float, float] | None) -> str:
        if cell_bbox is None:
            return ""
        rect = pymupdf.Rect(cell_bbox)
        raw = page.get_text("text", clip=rect) or ""
        cleaned = _norm_ws(raw)
        # Fix hyphen-space artifact like "E -Commrce" -> "E-Commrce"
        cleaned = re.sub(r"([A-Za-z])\s+-\s*([A-Za-z])", r"\1-\2", cleaned)
        return cleaned

    def _extract_tables_on_page(
        self,
        page: pymupdf.Page,
        page_number: int,
        paper_id: str,
        text_blocks: list[dict],
        asset_dir: Path | None,
    ) -> tuple[list[dict], set[int]]:
        """
        Extract tables using PyMuPDF `find_tables()` + per-cell bbox clipping.
        Returns (table_items, consumed_block_indices).
        """
        tables_out: list[dict] = []
        consumed_blocks: set[int] = set()

        finder = page.find_tables()
        for t_idx, tbl in enumerate(finder.tables):
            t_bbox = tuple(float(x) for x in tbl.bbox)
            rows_data: list[list[str]] = []
            requires_visual_review = False

            for row in tbl.rows:
                row_cells: list[str] = []
                for cell in row.cells:
                    raw_cell = (page.get_text("text", clip=pymupdf.Rect(cell)) or "").strip() if cell is not None else ""
                    cell_txt = self._extract_cell_text(page, cell)
                    raw_lines = [ln.strip() for ln in raw_cell.splitlines() if ln.strip()]
                    # Flag merged multi-row cells (e.g., stacked numeric results or long multi-line cells)
                    if len(raw_lines) >= 2 and (
                        len(cell_txt) > 60
                        or sum(1 for ln in raw_lines if re.search(r"\d", ln)) >= 2
                    ):
                        requires_visual_review = True
                    row_cells.append(cell_txt)
                if any(c for c in row_cells):
                    rows_data.append(row_cells)

            if len(rows_data) < 2:
                continue

            headers = rows_data[0]
            body_rows = rows_data[1:]

            # Validate column consistency, non-empty headers, and non-duplicate headers
            n_cols = len(headers)
            non_empty_headers = [h for h in headers if h]
            if (
                n_cols == 0
                or len(non_empty_headers) < n_cols
                or len(set(non_empty_headers)) != len(non_empty_headers)
            ):
                requires_visual_review = True
            for r in body_rows:
                if len(r) != n_cols:
                    requires_visual_review = True

            # Mark raw text blocks overlapping the table bbox as consumed
            overlapping_bis: list[int] = []
            for bi, blk in enumerate(text_blocks):
                if "lines" in blk and _rects_overlap(tuple(blk["bbox"]), t_bbox, pad=3.0):
                    consumed_blocks.add(bi)
                    overlapping_bis.append(bi)

            # Find nearest Table N: caption block above or below with horizontal overlap
            caption_text = ""
            table_number: int | None = None
            best_dist = 45.0
            best_cap_bi: int | None = None
            for bi, blk in enumerate(text_blocks):
                if bi in consumed_blocks or "lines" not in blk:
                    continue
                bb = blk["bbox"]
                horiz_overlap = min(bb[2], t_bbox[2]) - max(bb[0], t_bbox[0])
                if horiz_overlap <= 20.0:
                    continue
                btxt = _norm_ws(
                    " ".join("".join(s["text"] for s in ln["spans"]) for ln in blk["lines"])
                )
                m = _TABLE_CAPTION_RE.match(btxt)
                if not m:
                    continue
                if bb[1] >= t_bbox[3] - 2:
                    dist = bb[1] - t_bbox[3]
                elif t_bbox[1] >= bb[3] - 2:
                    dist = t_bbox[1] - bb[3]
                else:
                    dist = 0.0
                if dist < best_dist:
                    best_dist = dist
                    caption_text = btxt
                    table_number = int(m.group(1))
                    best_cap_bi = bi

            if best_cap_bi is not None:
                consumed_blocks.add(best_cap_bi)

            # Build structured retrieval representation with headers alongside rows
            lines_repr = []
            if caption_text:
                lines_repr.append(caption_text)
            elif table_number is not None:
                lines_repr.append(f"Table {table_number}")
            else:
                lines_repr.append(f"Table (Page {page_number})")
            if requires_visual_review:
                lines_repr.append("[Visual review required: ambiguous or merged table structure]")
            lines_repr.append("")
            lines_repr.append("Columns:")
            lines_repr.append(" | ".join(headers))
            lines_repr.append("")
            lines_repr.append("Rows:")
            for r in body_rows:
                lines_repr.append(" | ".join(r))
            structured_text = "\n".join(lines_repr)

            # Do not manufacture a confident row_records mapping when structure is ambiguous
            if requires_visual_review:
                row_records: list[dict] | None = None
            else:
                row_records = [
                    {headers[ci]: val for ci, val in enumerate(r)}
                    for r in body_rows
                ]

            bbox_list = [round(x, 2) for x in t_bbox]
            asset_path = None
            if asset_dir is not None:
                fname = f"{paper_id}_p{page_number}_table_{table_number or t_idx + 1}.png"
                asset_path = _save_region_crop(page, bbox_list, asset_dir / fname)

            tables_out.append({
                "type": "table",
                "paper_id": paper_id,
                "page": page_number,
                "table_number": table_number,
                "caption": caption_text or None,
                "headers": headers,
                "rows": body_rows,
                "row_records": row_records,
                "text": structured_text,
                "content": structured_text,
                "font_size": 9.0,
                "bold": False,
                "extraction_method": "pymupdf_find_tables_cell_clip",
                "confidence": None,
                "requires_visual_review": requires_visual_review,
                "evidence_review_status": (
                    "requires_visual_review" if requires_visual_review else "verified"
                ),
                "source_bbox": bbox_list,
                "asset_path": asset_path,
                "_order_idx": min(overlapping_bis) if overlapping_bis else len(text_blocks),
            })

        return tables_out, consumed_blocks

    def _reconstruct_equation_latex(self, eq_spans: list[dict]) -> tuple[str, str | None, bool]:
        """
        Reconstruct LaTeX from math-font spans and 2D bounding boxes.
        Returns (latex_str, equation_number, requires_visual_review).
        """
        requires_visual_review = False
        eq_number: str | None = None

        # Separate right-margin equation number e.g. "(1)"
        body_spans: list[dict] = []
        for sp in eq_spans:
            stxt = sp["text"].strip()
            m = _EQ_NUM_RE.match(stxt)
            if m and not _is_math_font(sp["font"]) and sp["bbox"][0] > 230:
                eq_number = m.group(1)
            else:
                body_spans.append(sp)

        if not body_spans:
            return "", eq_number, True

        def _span_y_ref(sp: dict) -> float:
            if "origin" in sp and sp["origin"] is not None:
                return float(sp["origin"][1])
            return (sp["bbox"][1] + sp["bbox"][3]) / 2.0

        normal_sizes = [sp["size"] for sp in body_spans if sp["size"] >= 9.0]
        base_size = max(normal_sizes) if normal_sizes else max(sp["size"] for sp in body_spans)

        # Identify CMEX big operators and bind their vertically stacked limits
        used_indices: set[int] = set()
        tokens: list[dict] = []

        for idx, sp in enumerate(body_spans):
            if sp["font"].startswith("CMEX"):
                glyph = sp["text"].strip()
                op_tex = _CMEX_OPERATOR_MAP.get(glyph)
                if op_tex is None:
                    op_tex = glyph
                    requires_visual_review = True
                used_indices.add(idx)

                op_x0, op_y0, op_x1, op_y1 = sp["bbox"]
                op_yc = (op_y0 + op_y1) / 2.0
                upper_parts: list[tuple[float, float, str]] = []
                lower_parts: list[tuple[float, float, str]] = []

                for j, other in enumerate(body_spans):
                    if j in used_indices:
                        continue
                    ox0, oy0, ox1, oy1 = other["bbox"]
                    if ox1 >= op_x0 - 4.0 and ox0 <= op_x1 + 4.0:
                        oyc = (oy0 + oy1) / 2.0
                        if oyc < op_yc - 4.0:
                            upper_parts.append((ox0, oyc, other["text"].strip()))
                            used_indices.add(j)
                        elif oyc > op_yc + 4.0:
                            lower_parts.append((ox0, oyc, other["text"].strip()))
                            used_indices.add(j)

                if len(lower_parts) >= 2 and (
                    max(y for _, y, _ in lower_parts) - min(y for _, y, _ in lower_parts) > 3.0
                ):
                    requires_visual_review = True
                if len(upper_parts) >= 2 and (
                    max(y for _, y, _ in upper_parts) - min(y for _, y, _ in upper_parts) > 3.0
                ):
                    requires_visual_review = True

                lower_str = "".join(t for _, _, t in sorted(lower_parts, key=lambda x: x[0]))
                upper_str = "".join(t for _, _, t in sorted(upper_parts, key=lambda x: x[0]))
                part = op_tex
                if lower_str:
                    part += f"_{{{lower_str}}}"
                if upper_str:
                    part += f"^{{{upper_str}}}"
                tokens.append({
                    "x0": op_x0,
                    "x1": op_x1,
                    "y_ref": _span_y_ref(sp),
                    "size": sp["size"],
                    "tex": part,
                    "subs": [],
                    "sups": [],
                    "accepts_scripts": False,
                })

        # Process remaining spans left-to-right, associating scripts with their
        # spatially nearest preceding base glyph using local baseline + x proximity.
        rem = [
            (idx, sp) for idx, sp in enumerate(body_spans)
            if idx not in used_indices
        ]
        rem.sort(key=lambda item: (item[1]["bbox"][0], item[1]["bbox"][1]))

        base_tokens: list[dict] = list(tokens)
        script_spans: list[tuple[dict, str]] = []

        for _, sp in rem:
            txt = sp["text"]
            if not txt.strip():
                continue

            font = sp["font"]
            if font.startswith("CMSY"):
                mapped = ""
                for ch in txt:
                    if ch in _CMSY_MAP:
                        mapped += _CMSY_MAP[ch]
                    elif ch.isspace():
                        mapped += " "
                    else:
                        mapped += ch
                        requires_visual_review = True
                txt = mapped

            stripped = txt.strip()
            if stripped in _MATH_WORD_FUNCTIONS:
                stripped = rf"\{stripped}"

            is_small = sp["size"] < base_size * 0.85
            if is_small:
                script_spans.append((sp, stripped))
            else:
                base_tokens.append({
                    "x0": sp["bbox"][0],
                    "x1": sp["bbox"][2],
                    "y_ref": _span_y_ref(sp),
                    "size": sp["size"],
                    "tex": stripped,
                    "subs": [],
                    "sups": [],
                    "accepts_scripts": True,
                })

        base_tokens.sort(key=lambda t: t["x0"])

        for sp, stripped in script_spans:
            sx0 = sp["bbox"][0]
            sy_ref = _span_y_ref(sp)
            # Find nearest preceding base token horizontally
            candidates = [
                b for b in base_tokens
                if b["accepts_scripts"] and b["x0"] <= sx0 + 1.0
            ]
            if not candidates:
                requires_visual_review = True
                base_tokens.append({
                    "x0": sx0,
                    "x1": sp["bbox"][2],
                    "y_ref": sy_ref,
                    "size": sp["size"],
                    "tex": stripped,
                    "subs": [],
                    "sups": [],
                    "accepts_scripts": False,
                })
                continue

            nearest_base = min(candidates, key=lambda b: abs(sx0 - b["x1"]))
            horiz_gap = sx0 - nearest_base["x1"]
            if horiz_gap > base_size * 0.85:
                # Script too far horizontally from any base -> ambiguous
                requires_visual_review = True
                base_tokens.append({
                    "x0": sx0,
                    "x1": sp["bbox"][2],
                    "y_ref": sy_ref,
                    "size": sp["size"],
                    "tex": stripped,
                    "subs": [],
                    "sups": [],
                    "accepts_scripts": False,
                })
                continue

            delta_y = sy_ref - nearest_base["y_ref"]
            if delta_y > 1.2:
                nearest_base["subs"].append((sx0, stripped))
            elif delta_y < -1.2:
                nearest_base["sups"].append((sx0, stripped))
            else:
                requires_visual_review = True
                base_tokens.append({
                    "x0": sx0,
                    "x1": sp["bbox"][2],
                    "y_ref": sy_ref,
                    "size": sp["size"],
                    "tex": stripped,
                    "subs": [],
                    "sups": [],
                    "accepts_scripts": False,
                })

        base_tokens.sort(key=lambda t: t["x0"])
        rendered_parts: list[str] = []
        for tok in base_tokens:
            piece = tok["tex"]
            if tok["subs"]:
                sub_str = "".join(s for _, s in sorted(tok["subs"], key=lambda x: x[0]))
                piece += f"_{{{sub_str}}}"
            if tok["sups"]:
                sup_str = "".join(s for _, s in sorted(tok["sups"], key=lambda x: x[0]))
                piece += f"^{{{sup_str}}}"
            rendered_parts.append(piece)

        latex = " ".join(p for p in rendered_parts if p)
        latex = re.sub(r"\s+([_^])", r"\1", latex)
        return latex.strip(), eq_number, requires_visual_review

    def _extract_equations_on_page(
        self,
        page: pymupdf.Page,
        page_number: int,
        paper_id: str,
        text_blocks: list[dict],
        consumed_blocks: set[int],
        asset_dir: Path | None,
    ) -> list[dict]:
        """Detect display equation block clusters and reconstruct LaTeX + provenance."""
        page_mid_x = float(page.rect.width) / 2.0
        eq_block_indices: list[int] = []
        for bi, blk in enumerate(text_blocks):
            if bi in consumed_blocks or "lines" not in blk:
                continue
            spans = [sp for ln in blk["lines"] for sp in ln["spans"] if sp["text"].strip()]
            if not spans:
                continue
            has_math_font = any(_is_math_font(sp["font"]) for sp in spans)
            # Display equations have math fonts and NO multi-word prose in regular text font
            prose_words = [
                w
                for sp in spans
                if not _is_math_font(sp["font"])
                for w in re.findall(r"[A-Za-z]{4,}", sp["text"])
                if w.lower() not in _MATH_WORD_FUNCTIONS
            ]
            if has_math_font and not prose_words:
                eq_block_indices.append(bi)

        if not eq_block_indices:
            return []

        # Group adjacent equation blocks sharing BOTH vertical band and column/horizontal proximity
        eq_block_indices.sort(key=lambda bi: (text_blocks[bi]["bbox"][1], text_blocks[bi]["bbox"][0]))
        clusters: list[list[int]] = []
        for bi in eq_block_indices:
            bb = text_blocks[bi]["bbox"]
            bb_xc = (bb[0] + bb[2]) / 2.0
            if not clusters:
                clusters.append([bi])
                continue
            prev_bboxes = [text_blocks[p]["bbox"] for p in clusters[-1]]
            c_x0 = min(b[0] for b in prev_bboxes)
            c_y0 = min(b[1] for b in prev_bboxes)
            c_x1 = max(b[2] for b in prev_bboxes)
            c_y1 = max(b[3] for b in prev_bboxes)
            c_xc = (c_x0 + c_x1) / 2.0

            vert_close = bb[1] <= c_y1 + 10.0 and bb[3] >= c_y0 - 10.0
            same_column = (bb_xc < page_mid_x and c_xc < page_mid_x) or (
                bb_xc >= page_mid_x and c_xc >= page_mid_x
            )
            horiz_close = bb[0] <= c_x1 + 90.0 and c_x0 <= bb[2] + 90.0
            if vert_close and (same_column or horiz_close):
                clusters[-1].append(bi)
            else:
                clusters.append([bi])

        equations_out: list[dict] = []
        for c_idx, cluster in enumerate(clusters):
            all_spans = [
                sp
                for bi in cluster
                for ln in text_blocks[bi]["lines"]
                for sp in ln["spans"]
                if sp["text"].strip()
            ]
            if len(all_spans) < 2:
                continue

            for bi in cluster:
                consumed_blocks.add(bi)

            bboxes = [tuple(float(x) for x in text_blocks[bi]["bbox"]) for bi in cluster]
            cluster_bbox = _union_bbox(bboxes)
            latex, eq_num, req_review = self._reconstruct_equation_latex(all_spans)
            raw_text = _norm_ws(" ".join(sp["text"] for sp in all_spans))

            eq_label = f"Equation ({eq_num})" if eq_num else f"Equation (Page {page_number})"
            text_repr = f"{eq_label}: {latex}" if latex else eq_label

            asset_path = None
            if asset_dir is not None:
                fname = f"{paper_id}_p{page_number}_eq_{eq_num or c_idx + 1}.png"
                asset_path = _save_region_crop(page, cluster_bbox, asset_dir / fname)

            equations_out.append({
                "type": "equation",
                "paper_id": paper_id,
                "page": page_number,
                "equation_number": eq_num,
                "latex": latex,
                "raw_text": raw_text,
                "text": text_repr,
                "content": text_repr,
                "font_size": 10.9,
                "bold": False,
                "extraction_method": "pymupdf_math_font_geometry",
                "confidence": None,
                "requires_visual_review": req_review,
                "evidence_review_status": (
                    "requires_visual_review" if req_review else "verified"
                ),
                "source_bbox": cluster_bbox,
                "asset_path": asset_path,
                "_order_idx": min(cluster),
            })

        return equations_out

    def parse(
        self,
        pdf_path: str | Path,
        paper_id: str | None = None,
        asset_dir: str | Path | None = None,
    ) -> list[dict]:
        """
        Parse a PDF into pages containing ordered text, table, equation, and figure items
        with full provenance metadata.
        """
        pdf_p = Path(pdf_path)
        pid = paper_id or pdf_p.stem
        assets_p = Path(asset_dir) if asset_dir is not None else None

        document = pymupdf.open(str(pdf_p))
        pages_out: list[dict] = []

        try:
            for page_number, page in enumerate(document, start=1):
                blocks = page.get_text("dict")["blocks"]

                tables_out, consumed_blocks = self._extract_tables_on_page(
                    page, page_number, pid, blocks, assets_p
                )
                equations_out = self._extract_equations_on_page(
                    page, page_number, pid, blocks, consumed_blocks, assets_p
                )

                content_items: list[tuple[int, float, float, dict]] = []
                figures_out: list[dict] = []

                for tbl in tables_out:
                    bb = tbl["source_bbox"]
                    order_idx = tbl.pop("_order_idx", len(blocks))
                    content_items.append((order_idx, bb[1], bb[0], tbl))
                for eq in equations_out:
                    bb = eq["source_bbox"]
                    order_idx = eq.pop("_order_idx", len(blocks))
                    content_items.append((order_idx, bb[1], bb[0], eq))

                for bi, blk in enumerate(blocks):
                    if bi in consumed_blocks or "lines" not in blk:
                        continue
                    bb = [round(float(x), 2) for x in blk["bbox"]]
                    blk_lines = []
                    for ln in blk["lines"]:
                        spans = ln["spans"]
                        ltxt = "".join(s["text"] for s in spans).strip()
                        if not ltxt:
                            continue
                        font_size = max(s["size"] for s in spans)
                        bold = any(bool(s["flags"] & 16) for s in spans)
                        blk_lines.append((ltxt, font_size, bold, [round(float(x), 2) for x in ln["bbox"]]))

                    if not blk_lines:
                        continue

                    joined_blk = _norm_ws(" ".join(t for t, _, _, _ in blk_lines))
                    fig_m = _FIGURE_CAPTION_RE.match(joined_blk)
                    if fig_m:
                        fig_num = int(fig_m.group(1))
                        fig_asset = None
                        if assets_p is not None:
                            fig_asset = _save_region_crop(
                                page, bb, assets_p / f"{pid}_p{page_number}_fig_{fig_num}.png"
                            )
                        fig_item = {
                            "type": "figure",
                            "paper_id": pid,
                            "page": page_number,
                            "figure_number": fig_num,
                            "caption": joined_blk,
                            "text": joined_blk,
                            "content": joined_blk,
                            "font_size": blk_lines[0][1],
                            "bold": blk_lines[0][2],
                            "extraction_method": "pymupdf_figure_caption",
                            "confidence": None,
                            "requires_visual_review": True,
                            "evidence_review_status": "requires_visual_review",
                            "source_bbox": bb,
                            "asset_path": fig_asset,
                        }
                        figures_out.append(fig_item)
                        content_items.append((bi, bb[1], bb[0], fig_item))
                        continue

                    for ltxt, fsize, bld, lbb in blk_lines:
                        text_item = {
                            "type": "text",
                            "paper_id": pid,
                            "page": page_number,
                            "text": ltxt,
                            "font_size": fsize,
                            "bold": bld,
                            "extraction_method": "pymupdf_dict_line",
                            "confidence": None,
                            "requires_visual_review": False,
                            "evidence_review_status": "verified",
                            "source_bbox": lbb,
                        }
                        content_items.append((bi, lbb[1], lbb[0], text_item))

                content_items.sort(key=lambda x: (x[0], x[1], x[2]))
                pages_out.append({
                    "page": page_number,
                    "content": [it for _, _, _, it in content_items],
                    "tables": tables_out,
                    "equations": equations_out,
                    "figures": figures_out,
                })
        finally:
            document.close()

        return pages_out
