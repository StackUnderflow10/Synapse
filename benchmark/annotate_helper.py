"""
Benchmark annotation helper (benchmark/annotate_helper.py).
- Extracts exact pipeline text using PDFParser -> SectionParser -> PaperChunker.clean_extraction_noise (unchanged).
- Prints extracted text with character offsets.
- Searches for exact substring quotes and outputs {quote, start, end} JSON.
No ranking, no embeddings, no model calls.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ingestion.chunker import PaperChunker
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser


def extract_pipeline_text(pdf_path: str) -> str:
    pages = PDFParser().parse(pdf_path)
    sections = SectionParser().organize(pages)
    blocks = []
    for sec in sections:
        cleaned = PaperChunker.clean_extraction_noise(
            sec["content"],
            section_name=sec["section"],
        ).strip()
        if not cleaned:
            continue
        blocks.append(f"Section: {sec['section']} | Page: {sec['page']}\n{cleaned}")
    return "\n\n".join(blocks)


def cmd_extract(pdf_path: str, out_path: str) -> None:
    text = extract_pipeline_text(pdf_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Wrote {len(text)} chars to {out_path}")


def cmd_show(text_path: str, start: int, end: int | None) -> None:
    with open(text_path, encoding="utf-8") as f:
        text = f.read()
    end = len(text) if end is None else min(end, len(text))
    pos = max(0, start)
    while pos < end:
        nl = text.find("\n", pos, end)
        line_end = end if nl == -1 else nl
        print(f"[{pos}:{line_end}] {text[pos:line_end]}")
        if nl == -1:
            break
        pos = nl + 1


def cmd_find(text_path: str, quote: str) -> None:
    with open(text_path, encoding="utf-8") as f:
        text = f.read()
    matches = []
    pos = 0
    while True:
        idx = text.find(quote, pos)
        if idx == -1:
            break
        matches.append({"quote": quote, "start": idx, "end": idx + len(quote)})
        pos = idx + 1
    if not matches:
        print("No exact match found.", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(matches, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Benchmark annotation helper (no retriever/LLM).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract pipeline text from a PDF.")
    p_ext.add_argument("pdf_path")
    p_ext.add_argument("out_path")

    p_show = sub.add_parser("show", help="Print extracted text with [start:end] char offsets.")
    p_show.add_argument("text_path")
    p_show.add_argument("--start", type=int, default=0)
    p_show.add_argument("--end", type=int, default=None)

    p_find = sub.add_parser("find", help="Find exact substring offsets for a quote.")
    p_find.add_argument("text_path")
    p_find.add_argument("quote")

    args = parser.parse_args()
    if args.cmd == "extract":
        cmd_extract(args.pdf_path, args.out_path)
    elif args.cmd == "show":
        cmd_show(args.text_path, args.start, args.end)
    elif args.cmd == "find":
        cmd_find(args.text_path, args.quote)


if __name__ == "__main__":
    main()
