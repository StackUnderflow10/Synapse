"""
Isolated Experimental V3.1 Chunker (app/ingestion/chunker_v3_1.py).

Tests the architectural hypothesis:
  Preserve the unbroken V2 prose chunk stream as the baseline text layer,
  and add V3 structured elements (tables, equations, figures) as supplemental
  chunks with parent/child links and separate `search_text` vs `evidence_text`.

Does NOT modify V1, V2, or existing V3 modules.
"""
import copy
import re
from pathlib import Path

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.ingestion.chunker_v2 import PaperChunkerV2
from app.ingestion.chunker_v3 import PaperChunkerV3
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.pdf_parser_v3 import PDFParserV3
from app.ingestion.section_parser_v2 import SectionParserV2


class PaperChunkerV3_1:
    """
    Hybrid-layer chunker combining:
      1. Unbroken V2 prose chunks (`layer="prose"`)
      2. Supplemental V3 structured chunks (`layer="structured"`, types: table/equation/figure)
         linked via `parent_prose_chunk_ids` / `child_structured_chunk_ids`, with
         `search_text` separated from `evidence_text`.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        enrich_structured_search_text: bool = False,
        neighbor_prose_word_limit: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.enrich_structured_search_text = enrich_structured_search_text
        self.neighbor_prose_word_limit = neighbor_prose_word_limit

    def build_chunks(
        self,
        paper_id: str,
        pdf_path: str | Path,
        asset_dir: str | Path | None = None,
    ) -> list[dict]:
        """Build V3.1 prose + supplemental structured chunks for a single PDF."""
        pdf_str = str(pdf_path)

        # 1. Baseline unbroken V2 prose layer
        v2_pages = PDFParser().parse(pdf_str)
        v2_sections = SectionParserV2().organize(v2_pages)
        v2_chunks = PaperChunkerV2(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        ).create_chunks(paper_id, v2_sections)

        prose_chunks: list[dict] = []
        for idx, c in enumerate(v2_chunks):
            prose_chunks.append({
                **copy.deepcopy(c),
                "chunk_id": f"{paper_id}_v3_1_prose_{idx}",
                "v2_chunk_id": c["chunk_id"],
                "type": "text",
                "layer": "prose",
                "search_text": c["text"],
                "content": c["evidence_text"],
                "extraction_method": "pymupdf_v2_prose_stream",
                "confidence": None,
                "requires_visual_review": False,
                "evidence_review_status": "verified",
                "verification_scope": "automated_prose_extraction",
                "source_bbox": None,
                "asset_path": None,
                "child_structured_chunk_ids": [],
            })

        # 2. Supplemental V3 structured layer (tables, equations, figures only)
        v3_pages = PDFParserV3().parse(pdf_str, paper_id=paper_id, asset_dir=asset_dir)
        v3_all = PaperChunkerV3(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        ).create_chunks_from_pages(paper_id, v3_pages)

        prose_by_id = {c["chunk_id"]: c for c in prose_chunks}
        struct_chunks: list[dict] = []
        s_idx = 0

        for sc in v3_all:
            if sc.get("type") not in ("table", "equation", "figure"):
                continue

            struct_cid = f"{paper_id}_v3_1_struct_{s_idx}"
            s_idx += 1

            # Parent prose chunks: prefer (page, section, subsection), then (page, section),
            # then same-page non-reference fallback so unrelated sections are not attached.
            parents = [
                pc for pc in prose_chunks
                if pc["page"] == sc["page"]
                and pc["section"] == sc["section"]
                and pc.get("subsection") == sc.get("subsection")
            ]
            parent_link_method = "same_page_section_subsection"
            if not parents:
                parents = [
                    pc for pc in prose_chunks
                    if pc["page"] == sc["page"] and pc["section"] == sc["section"]
                ]
                parent_link_method = "same_page_section"
            if not parents:
                parents = [
                    pc for pc in prose_chunks
                    if pc["page"] == sc["page"] and pc.get("section") != "references"
                ]
                parent_link_method = "same_page_fallback" if parents else "none"

            parent_ids = [pc["chunk_id"] for pc in parents]
            for pid in parent_ids:
                prose_by_id[pid]["child_structured_chunk_ids"].append(struct_cid)

            sec_label = (
                f"{sc['section']} > {sc['subsection']}"
                if sc.get("subsection")
                else sc["section"]
            )
            ev_text = sc["evidence_text"]
            context_parent_ids: list[str] = []

            if self.enrich_structured_search_text:
                enrich_parts = [f"Section: {sec_label}"]
                if sc.get("heading"):
                    enrich_parts.append(f"Heading: {sc['heading']}")
                if sc.get("caption"):
                    enrich_parts.append(f"Caption: {sc['caption']}")
                if sc.get("type") == "equation" and sc.get("raw_text"):
                    enrich_parts.append(f"Raw Math: {sc['raw_text']}")
                selected_parents = self._select_neighbor_parents(sc, parents)
                if selected_parents:
                    context_parent_ids = [p["chunk_id"] for p in selected_parents]
                    per_parent_limit = max(1, self.neighbor_prose_word_limit // len(selected_parents))
                    neighbor_snippets: list[str] = []
                    for p in selected_parents:
                        words = p["cleaned_text"].split()[:per_parent_limit]
                        if words:
                            neighbor_snippets.append(" ".join(words))
                    if neighbor_snippets:
                        enrich_parts.append("Context: " + " ... ".join(neighbor_snippets))
                enrich_parts.append(ev_text)
                search_text = "\n\n".join(enrich_parts)
            else:
                search_text = f"Section: {sec_label}\n\n{ev_text}"

            struct_chunks.append({
                **copy.deepcopy(sc),
                "chunk_id": struct_cid,
                "v3_chunk_id": sc["chunk_id"],
                "layer": "structured",
                "parent_prose_chunk_ids": parent_ids,
                "parent_link_method": parent_link_method,
                "context_parent_chunk_ids": context_parent_ids,
                "verification_scope": (
                    "requires_visual_review"
                    if sc.get("requires_visual_review")
                    else "automated_structured_extraction"
                ),
                "search_text": search_text,
                # `text` is what BM25Retriever and DenseRetriever index; `evidence_text` stays untouched
                "text": search_text,
                "evidence_text": ev_text,
            })

        return prose_chunks + struct_chunks

    @staticmethod
    def _select_neighbor_parents(sc: dict, parents: list[dict]) -> list[dict]:
        """Select up to 2 nearest/most relevant parent prose chunks for search_text enrichment."""
        if not parents:
            return []
        if len(parents) == 1:
            return parents

        # Prefer parents that explicitly reference this table/figure/equation number
        ref_patterns: list[str] = []
        if sc.get("table_number"):
            ref_patterns.append(rf"\btable\s+{re.escape(str(sc['table_number']))}\b")
        if sc.get("figure_number"):
            ref_patterns.append(rf"\b(?:figure|fig\.?)\s+{re.escape(str(sc['figure_number']))}\b")
        if sc.get("equation_number"):
            eq_num = re.escape(str(sc["equation_number"]))
            ref_patterns.append(rf"(?:\beq\.?(?:uation)?\s*\(?{eq_num}\)?|\({eq_num}\))")

        mentioning: list[dict] = []
        if ref_patterns:
            combined = re.compile("|".join(ref_patterns), re.IGNORECASE)
            mentioning = [p for p in parents if combined.search(p.get("cleaned_text", ""))]
        if mentioning:
            return mentioning[:2]

        # Otherwise pick first and last (nearest preceding/following in section order on page)
        return [parents[0], parents[-1]] if len(parents) > 1 else parents[:1]
