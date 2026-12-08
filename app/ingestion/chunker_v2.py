"""
Experimental V2 Paper Chunker (app/ingestion/chunker_v2.py).

Respects SectionParserV2 section/subsection boundaries, prevents cross-boundary
overlap, supports configurable chunk size/overlap, detects caption markers,
and preserves exact original evidence substrings via token character offsets.
"""
import re

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.ingestion.chunker import PaperChunker

CAPTION_MARKER_RE = re.compile(r"\b(Figure|Table)\s+(\d+)\s*[:.]")
TOKEN_SPAN_RE = re.compile(r"\S+")


class PaperChunkerV2:
    """Boundary-respecting chunker paired with SectionParserV2."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ):
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, "
                f"got overlap={chunk_overlap}, size={chunk_size}"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def extract_caption_markers(text: str) -> list[str]:
        """Identify textual Figure/Table caption markers present in the text."""
        seen: set[str] = set()
        markers: list[str] = []
        for match in CAPTION_MARKER_RE.finditer(text):
            label = f"{match.group(1)} {match.group(2)}"
            if label not in seen:
                seen.add(label)
                markers.append(label)
        return markers

    def chunk_text_with_offsets(self, raw_text: str) -> list[tuple[str, int, int]]:
        """
        Split raw section/subsection content into overlapping word windows while
        slicing directly from raw_text via token character offsets so original
        whitespace and line breaks are preserved verbatim.
        """
        tokens = list(TOKEN_SPAN_RE.finditer(raw_text))
        if not tokens:
            return []

        spans: list[tuple[str, int, int]] = []
        start_tok = 0
        while start_tok < len(tokens):
            end_tok = min(start_tok + self.chunk_size, len(tokens))
            char_start = tokens[start_tok].start()
            char_end = tokens[end_tok - 1].end()
            spans.append((raw_text[char_start:char_end], char_start, char_end))
            if end_tok == len(tokens):
                break
            start_tok = end_tok - self.chunk_overlap
        return spans

    def chunk_text(self, text: str) -> list[str]:
        """Return exact evidence text slices for each chunk window."""
        return [evidence for evidence, _, _ in self.chunk_text_with_offsets(text)]

    def create_chunks(self, paper_id: str, sections: list[dict]) -> list[dict]:
        """Create boundary-respecting chunks with exact evidence substrings and offsets."""
        all_chunks: list[dict] = []
        global_chunk_index = 0

        for sec in sections:
            section_name = sec["section"]
            subsection_name = sec.get("subsection")
            raw_content = sec["content"]

            window_spans = self.chunk_text_with_offsets(raw_content)
            if not window_spans:
                continue

            section_label = (
                f"{section_name} > {subsection_name}"
                if subsection_name
                else section_name
            )

            for local_index, (evidence_text, char_start, char_end) in enumerate(window_spans):
                if len(evidence_text.strip()) < 20:
                    continue

                cleaned_for_retrieval = PaperChunker.clean_extraction_noise(
                    evidence_text,
                    section_name=section_name,
                ).strip()
                caption_markers = self.extract_caption_markers(evidence_text)
                contextualized_text = f"Section: {section_label}\n\n{cleaned_for_retrieval}"

                all_chunks.append({
                    "chunk_id": f"{paper_id}_v2_chunk_{global_chunk_index}",
                    "paper_id": paper_id,
                    "section": section_name,
                    "subsection": subsection_name,
                    "heading": sec.get("heading"),
                    "hierarchy": list(sec.get("hierarchy", [])),
                    "is_appendix": bool(sec.get("is_appendix", False)),
                    "page": sec["page"],
                    "chunk_index": local_index,
                    "char_start": char_start,
                    "char_end": char_end,
                    "caption_markers": caption_markers,
                    "evidence_text": evidence_text,
                    "cleaned_text": cleaned_for_retrieval,
                    "text": contextualized_text,
                })
                global_chunk_index += 1

        return all_chunks
