"""
Isolated corpus builder for the Synapse Gate 1 benchmark.
Reproduces production PDFParser -> SectionParser -> PaperChunker without touching ChromaDB.
"""
from pathlib import Path

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.ingestion.chunker import PaperChunker
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser


def build_paper_chunks(paper_id: str, pdf_path: str | Path) -> list[dict]:
    """Extract and chunk a single PDF using the exact production ingestion pipeline."""
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF not found for {paper_id}: {pdf_path}")

    pages = PDFParser().parse(str(pdf_file))
    sections = SectionParser().organize(pages)
    return PaperChunker().create_chunks(paper_id, sections)


def build_benchmark_corpus(paper_pdf_map: dict[str, str | Path]) -> list[dict]:
    """Build deterministic in-memory chunk corpus for all benchmark papers."""
    all_chunks: list[dict] = []
    for paper_id in sorted(paper_pdf_map):
        all_chunks.extend(build_paper_chunks(paper_id, paper_pdf_map[paper_id]))
    return all_chunks


def get_chunking_config() -> dict:
    return {
        "chunk_size_words": CHUNK_SIZE,
        "chunk_overlap_words": CHUNK_OVERLAP,
    }
