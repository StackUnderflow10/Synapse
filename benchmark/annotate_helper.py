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
from benchmark.text_integrity import (
    compute_canonical_sha256,
    read_canonical_text,
    write_canonical_text,
)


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


def cmd_extract(pdf_path: str, out_path: str, paper_json: str | None = None) -> None:
    text = extract_pipeline_text(pdf_path)
    canonical = write_canonical_text(out_path, text)
    digest = compute_canonical_sha256(canonical)
    print(f"Wrote {len(canonical)} chars to {out_path} (sha256={digest})")

    if paper_json:
        if os.path.isfile(paper_json):
            with open(paper_json, encoding="utf-8") as f:
                data = json.load(f)
            existing_path = data.get("extracted_text_path")
            if existing_path:
                norm_existing = os.path.normcase(os.path.normpath(os.path.abspath(existing_path)))
                norm_out = os.path.normcase(os.path.normpath(os.path.abspath(out_path)))
                if norm_existing != norm_out:
                    raise ValueError(
                        f"Refusing to update {paper_json}: existing extracted_text_path "
                        f"'{existing_path}' differs from output path '{out_path}'."
                    )
            else:
                data["extracted_text_path"] = out_path
            data["extracted_text_sha256"] = digest
        else:
            stem = os.path.splitext(os.path.basename(pdf_path))[0]
            data = {
                "paper_id": stem,
                "arxiv_id": stem,
                "extracted_text_path": out_path,
                "extracted_text_sha256": digest,
                "questions": [],
            }
            os.makedirs(os.path.dirname(paper_json) or ".", exist_ok=True)
        with open(paper_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Updated {paper_json} with extracted_text_sha256={digest}")


def cmd_show(text_path: str, start: int, end: int | None) -> None:
    text = read_canonical_text(text_path)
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
    text = read_canonical_text(text_path)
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
    p_ext.add_argument("--paper-json", default=None, help="Optional paper JSON path to populate extracted_text_sha256.")

    p_show = sub.add_parser("show", help="Print extracted text with [start:end] char offsets.")
    p_show.add_argument("text_path")
    p_show.add_argument("--start", type=int, default=0)
    p_show.add_argument("--end", type=int, default=None)

    p_find = sub.add_parser("find", help="Find exact substring offsets for a quote.")
    p_find.add_argument("text_path")
    p_find.add_argument("quote")

    args = parser.parse_args()
    if args.cmd == "extract":
        cmd_extract(args.pdf_path, args.out_path, paper_json=args.paper_json)
    elif args.cmd == "show":
        cmd_show(args.text_path, args.start, args.end)
    elif args.cmd == "find":
        cmd_find(args.text_path, args.quote)


if __name__ == "__main__":
    main()
