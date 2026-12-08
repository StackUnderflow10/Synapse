"""
Structural V1 vs V2 Ingestion Comparison (debug/compare_ingestion_v1_v2.py).

Compares production SectionParser + PaperChunker (V1) against experimental
SectionParserV2 + PaperChunkerV2 (V2) on the 5 benchmark PDFs without running
retrieval or modifying any benchmark annotations/results.
"""
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ingestion.chunker import PaperChunker
from app.ingestion.chunker_v2 import PaperChunkerV2
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser
from app.ingestion.section_parser_v2 import SectionParserV2
from benchmark.run_gate1 import resolve_pdf_for_paper

PAPERS = ("2111.08647", "2212.10535", "2305.13062", "2402.01149", "2402.02998")
PDF_DIR = Path("debug/paper_preflight/pdfs")
OUT_REPORT = Path("benchmark/outputs/exploratory_paper_scoped/v2_ingestion_comparison_r2.md")


def _word_stats(chunks: list[dict], key: str = "text") -> dict:
    counts = [len(c[key].split()) for c in chunks]
    if not counts:
        return {"min": 0, "median": 0, "mean": 0.0, "max": 0}
    return {
        "min": min(counts),
        "median": int(statistics.median(counts)),
        "mean": round(statistics.mean(counts), 1),
        "max": max(counts),
    }


def run_comparison() -> str:
    if OUT_REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {OUT_REPORT}")

    pdf_parser = PDFParser()
    v1_sec_parser = SectionParser()
    v1_chunker = PaperChunker()
    v2_sec_parser = SectionParserV2()
    v2_chunker = PaperChunkerV2()

    rows = []
    spot_checks = []

    for pid in PAPERS:
        pdf_path = resolve_pdf_for_paper(pid, PDF_DIR)
        pages = pdf_parser.parse(str(pdf_path))

        v1_sections = v1_sec_parser.organize(pages)
        v1_chunks = v1_chunker.create_chunks(pid, v1_sections)
        v1_unique_secs = len({s["section"] for s in v1_sections})
        v1_app_blocks = sum(1 for s in v1_sections if s["section"] == "appendix")
        v1_ref_blocks = sum(1 for s in v1_sections if s["section"] == "references")
        v1_stats = _word_stats(v1_chunks, key="text")

        v2_sections = v2_sec_parser.organize(pages)
        v2_chunks = v2_chunker.create_chunks(pid, v2_sections)
        # Verify exact substring invariant on every V2 chunk
        for c in v2_chunks:
            matching_secs = [
                s["content"]
                for s in v2_sections
                if (s["section"], s["subsection"], s["page"]) == (c["section"], c["subsection"], c["page"])
            ]
            assert any(
                raw_sec[c["char_start"]:c["char_end"]] == c["evidence_text"]
                for raw_sec in matching_secs
            )
        v2_unique_secs = len({(s["section"], s["subsection"]) for s in v2_sections})
        v2_app_blocks = sum(1 for s in v2_sections if s.get("is_appendix"))
        v2_ref_blocks = sum(1 for s in v2_sections if s["section"] == "references")
        v2_stats = _word_stats(v2_chunks, key="evidence_text")

        rows.append({
            "pid": pid,
            "v1_blocks": len(v1_sections),
            "v1_unique": v1_unique_secs,
            "v1_app": v1_app_blocks,
            "v1_ref": v1_ref_blocks,
            "v1_chunks": len(v1_chunks),
            "v1_stats": v1_stats,
            "v2_blocks": len(v2_sections),
            "v2_unique": v2_unique_secs,
            "v2_app": v2_app_blocks,
            "v2_ref": v2_ref_blocks,
            "v2_chunks": len(v2_chunks),
            "v2_stats": v2_stats,
        })

        if pid in ("2111.08647", "2212.10535", "2402.02998"):
            subs = sorted({
                f"{s['section']}:{s['subsection']}"
                for s in v2_sections
                if s.get("subsection")
            })
            spot_checks.append((pid, subs))

    lines = [
        "# Experimental V2 Ingestion & Chunking Structural Comparison",
        "",
        "> **Scope Notice:** This report compares structural parsing and chunking outputs only (no retrieval, reranking, or official Gate 1 evaluation was executed).",
        "",
        "## 1. Summary Table (V1 vs. V2 at `chunk_size=500`, `chunk_overlap=75`)",
        "",
        "| Paper | V1 Unique Secs (Blocks) | V2 Unique Sec/Sub (Blocks) | V1 Appendix / Ref Blocks | V2 Appendix / Ref Blocks | V1 Chunks | V2 Chunks | V1 Words (min/med/mean/max) | V2 Words (min/med/mean/max) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        s1, s2 = r["v1_stats"], r["v2_stats"]
        lines.append(
            f"| `{r['pid']}` | {r['v1_unique']} ({r['v1_blocks']}) | {r['v2_unique']} ({r['v2_blocks']}) | "
            f"{r['v1_app']} / {r['v1_ref']} | {r['v2_app']} / {r['v2_ref']} | "
            f"{r['v1_chunks']} | {r['v2_chunks']} | "
            f"{s1['min']}/{s1['median']}/{s1['mean']}/{s1['max']} | "
            f"{s2['min']}/{s2['median']}/{s2['mean']}/{s2['max']} |"
        )

    lines.extend([
        "",
        "## 2. Key Structural Spot-Checks",
        "",
    ])
    for pid, subs in spot_checks:
        lines.append(f"### `{pid}` Recognized Subsections & Appendices ({len(subs)} unique)")
        for sub in subs:
            lines.append(f"- `{sub}`")
        lines.append("")

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(content, encoding="utf-8")
    return content


if __name__ == "__main__":
    report = run_comparison()
    print(report)
