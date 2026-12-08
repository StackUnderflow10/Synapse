"""
Item 10a: Synapse Benchmark Paper Shortlist Preflight (debug/paper_preflight/run_paper_preflight.py).
Phases 1-5:
  --fetch   : Resolve canonical arXiv metadata and download pinned PDFs to debug/paper_preflight/pdfs/.
  --analyze : Run read-only duplicate audit, production PDFParser->SectionParser->PaperChunker,
              BGE tokenization, and PyMuPDF layout/page inspection (offline).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

CANDIDATES = [
    ("2305.13062", "Table-heavy empirical/benchmark paper"),
    ("2402.02998", "Equations, mathematical derivations and appendix"),
    ("2402.01149", "Architecture diagrams and multi-part figures"),
    ("2312.08782", "Long survey-style paper with taxonomy and multi-panel figures"),
    ("2212.10535", "Mathematical reasoning survey with methods, datasets and appendix"),
    ("2111.08647", "Alternative benchmark/data-centric paper with tables and experiments"),
]

PREFLIGHT_DIR = Path("debug/paper_preflight")
PDF_DIR = PREFLIGHT_DIR / "pdfs"
META_CACHE_PATH = PREFLIGHT_DIR / "arxiv_metadata.json"
RESULTS_JSON_PATH = PREFLIGHT_DIR / "paper_shortlist_preflight.json"

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_arxiv_metadata_and_pdfs() -> dict:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    ids_csv = ",".join(cid for cid, _ in CANDIDATES)
    api_url = f"https://export.arxiv.org/api/query?id_list={ids_csv}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Synapse-Preflight/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    entries = root.findall("atom:entry", ATOM_NS)
    meta_by_id = {}

    for entry in entries:
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
        # e.g. http://arxiv.org/abs/2305.13062v2
        id_ver = raw_id.rsplit("/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", id_ver)
        ver_m = re.search(r"(v\d+)$", id_ver)
        version = ver_m.group(1) if ver_m else "v1"

        title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=ATOM_NS)).strip()
        abstract = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ATOM_NS)).strip()
        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()
        pub_year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            a.findtext("atom:name", default="", namespaces=ATOM_NS).strip()
            for a in entry.findall("atom:author", ATOM_NS)
        ]

        pdf_url = f"https://arxiv.org/pdf/{id_ver}.pdf"
        pdf_path = PDF_DIR / f"{id_ver}.pdf"
        if not pdf_path.exists():
            time.sleep(1.0)
            dl_req = urllib.request.Request(pdf_url, headers={"User-Agent": "Synapse-Preflight/1.0"})
            with urllib.request.urlopen(dl_req, timeout=60) as dl_resp:
                pdf_bytes = dl_resp.read()
            pdf_path.write_bytes(pdf_bytes)
        else:
            pdf_bytes = pdf_path.read_bytes()

        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        meta_by_id[base_id] = {
            "arxiv_id": base_id,
            "version": version,
            "id_with_version": id_ver,
            "title": title,
            "authors": authors,
            "published": published,
            "publication_year": pub_year,
            "abstract": abstract,
            "pdf_url": pdf_url,
            "local_pdf_path": str(pdf_path).replace("\\", "/"),
            "file_size_bytes": len(pdf_bytes),
            "pdf_sha256": sha256,
            "download_ok": len(pdf_bytes) > 1000 and pdf_bytes[:4] == b"%PDF",
        }
        print(f"Fetched {id_ver}: {title} ({len(pdf_bytes)} bytes)")

    META_CACHE_PATH.write_text(json.dumps(meta_by_id, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_by_id


def run_duplicate_audit() -> dict:
    cand_ids = [cid for cid, _ in CANDIDATES]
    data_pdfs = [p.replace("\\", "/") for p in glob.glob("data/papers/*")]
    data_parsed = [p.replace("\\", "/") for p in glob.glob("data/parsed/*")]
    bench_papers = [p.replace("\\", "/") for p in glob.glob("benchmark/papers/*")]

    debug_hits = {cid: [] for cid in cand_ids}
    for p in glob.glob("debug/**/*", recursive=True):
        if os.path.isfile(p) and "paper_preflight" not in p and p.endswith((".json", ".csv", ".md", ".py")):
            txt = open(p, encoding="utf-8", errors="ignore").read()
            for cid in cand_ids:
                if cid in txt:
                    debug_hits[cid].append(p.replace("\\", "/"))

    chroma_info = {"checked": False, "collections": [], "error": None}
    try:
        import chromadb
        from app.config import CHROMA_DIR

        if CHROMA_DIR.exists():
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            for col in client.list_collections():
                res = col.get(include=["metadatas"])
                pids = sorted({m.get("paper_id") for m in (res.get("metadatas") or []) if m})
                chroma_info["collections"].append({
                    "name": col.name,
                    "chunk_count": len(res.get("ids") or []),
                    "paper_ids": pids,
                })
            chroma_info["checked"] = True
        else:
            chroma_info["error"] = "CHROMA_DIR does not exist"
    except Exception as exc:
        chroma_info["error"] = f"{type(exc).__name__}: {exc}"

    per_candidate = {}
    all_chroma_pids = {pid for c in chroma_info["collections"] for pid in c["paper_ids"]}
    for cid in cand_ids:
        in_pdfs = any(cid in p for p in data_pdfs)
        in_bench = any(cid in p for p in bench_papers)
        in_chroma = cid in all_chroma_pids
        in_debug = len(debug_hits[cid]) > 0
        per_candidate[cid] = {
            "exists_as_pdf": in_pdfs,
            "in_benchmark": in_bench,
            "in_chromadb": in_chroma,
            "in_debug_artifacts": in_debug,
            "duplicate_or_prior_use": in_pdfs or in_bench or in_chroma or in_debug,
        }

    return {
        "data_papers": data_pdfs,
        "data_parsed": data_parsed,
        "benchmark_papers": bench_papers,
        "chroma": chroma_info,
        "per_candidate": per_candidate,
    }


def analyze_candidates() -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import pymupdf
    from transformers import AutoTokenizer

    from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
    from app.ingestion.chunker import PaperChunker
    from app.ingestion.pdf_parser import PDFParser
    from app.ingestion.section_parser import SectionParser

    if not META_CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing {META_CACHE_PATH}. Run with --fetch first.")
    meta_by_id = json.loads(META_CACHE_PATH.read_text(encoding="utf-8"))

    dup_audit = run_duplicate_audit()
    tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=True)
    pdf_parser = PDFParser()
    sec_parser = SectionParser()
    chunker = PaperChunker()

    papers_out = {}
    for cid, intended_role in CANDIDATES:
        m = meta_by_id[cid]
        pdf_path = m["local_pdf_path"]
        doc = pymupdf.open(pdf_path)
        pdf_meta = dict(doc.metadata or {})
        total_pages = len(doc)

        # Run actual production pipeline
        pages = pdf_parser.parse(pdf_path)
        sections = sec_parser.organize(pages)
        chunks = chunker.create_chunks(cid, sections)

        # Page-level extraction stats
        page_texts = [" ".join(it["text"] for it in p["content"]) for p in pages]
        page_word_counts = [len(t.split()) for t in page_texts]
        nonempty_pages = sum(1 for wc in page_word_counts if wc > 0)
        empty_pages = [i + 1 for i, wc in enumerate(page_word_counts) if wc == 0]
        short_pages = [(i + 1, wc) for i, wc in enumerate(page_word_counts) if 0 < wc < 50]

        full_text = "\n\n".join(page_texts)
        total_chars = len(full_text)
        total_words = sum(page_word_counts)
        replacement_chars = full_text.count("\ufffd")
        broken_hyphens = len(re.findall(r"[A-Za-z]{2,}-\s+[a-z]{2,}", full_text))

        # Repeated first/last lines across pages (running headers/footers)
        first_lines = [p["content"][0]["text"].strip() for p in pages if p["content"]]
        last_lines = [p["content"][-1]["text"].strip() for p in pages if p["content"]]
        rep_headers = {k: v for k, v in Counter(first_lines).items() if v >= 3}
        rep_footers = {k: v for k, v in Counter(last_lines).items() if v >= 3}

        # Structural parsing stats
        sec_names_ordered = []
        for s in sections:
            if s["section"] not in sec_names_ordered:
                sec_names_ordered.append(s["section"])

        cleaned_sections_text = "\n\n".join(
            PaperChunker.clean_extraction_noise(s["content"], section_name=s["section"]).strip()
            for s in sections
            if s["content"].strip()
        )
        fig_captions = re.findall(r"\bFigure\s+\d+:", cleaned_sections_text)
        tbl_captions = re.findall(r"\bTable\s+\d+:", cleaned_sections_text)
        eq_markers = len(re.findall(r"(?:\(\d+\)|=|\bEq\.|\bEquation\b|∑|√|≤|≥|∈|×)", cleaned_sections_text))
        multipanel_markers = len(re.findall(r"\([a-d]\)", cleaned_sections_text))

        # Chunking & dropped short chunks check
        dropped_short = 0
        for s in sections:
            cleaned = PaperChunker.clean_extraction_noise(s["content"], section_name=s["section"])
            for ch in chunker.chunk_text(cleaned):
                if len(ch.strip()) < 20:
                    dropped_short += 1

        chunks_per_sec = dict(Counter(c["section"] for c in chunks))
        chunk_word_lens = [len(c["text"].split()) for c in chunks]
        bge_tok_lens = [len(tok.encode(c["text"], add_special_tokens=True)) for c in chunks]
        gt_512 = sum(1 for tl in bge_tok_lens if tl > 512)

        # Layout / Visual inspection page selection (1-indexed)
        def _find_page(pred):
            for idx, pt in enumerate(page_texts, 1):
                if pred(pt):
                    return idx
            return None

        table_pg = _find_page(lambda t: bool(re.search(r"\bTable\s+\d+:", t)))
        eq_pg = _find_page(lambda t: len(re.findall(r"(?:=|\(\d+\)|∑|√|∈)", t)) >= 8)
        fig_pg = _find_page(lambda t: bool(re.search(r"\bFigure\s+\d+:", t)))
        app_pg = next((s["page"] for s in sections if s["section"] == "appendix"), None)
        prose_pg = next((i + 1 for i, wc in enumerate(page_word_counts) if wc > 200 and (i + 1) not in (table_pg, fig_pg, app_pg)), 2)

        # Check multi-column layout on prose_pg via PyMuPDF block x0 positions
        sample_blocks = doc[prose_pg - 1].get_text("blocks")
        page_mid_x = doc[prose_pg - 1].rect.width / 2.0
        left_blocks = sum(1 for b in sample_blocks if b[6] == 0 and b[2] < page_mid_x + 20)
        right_blocks = sum(1 for b in sample_blocks if b[6] == 0 and b[0] > page_mid_x - 20)
        is_two_col = left_blocks >= 2 and right_blocks >= 2

        inspected_pages = {}
        for label, pnum in [
            ("prose", prose_pg),
            ("table", table_pg),
            ("equation", eq_pg),
            ("figure", fig_pg),
            ("appendix", app_pg),
        ]:
            if pnum is not None and 1 <= pnum <= total_pages:
                fitz_text = doc[pnum - 1].get_text("text")
                parser_text = page_texts[pnum - 1]
                inspected_pages[label] = {
                    "page": pnum,
                    "fitz_snippet": fitz_text[:600],
                    "pdf_parser_snippet": parser_text[:600],
                }

        doc.close()

        papers_out[cid] = {
            "intended_role": intended_role,
            "arxiv_metadata": m,
            "pymupdf_version": pymupdf.__version__,
            "pdf_metadata": pdf_meta,
            "duplicate_status": dup_audit["per_candidate"][cid],
            "extraction_quality": {
                "total_pages": total_pages,
                "nonempty_pages": nonempty_pages,
                "empty_pages": empty_pages,
                "short_pages_lt50w": short_pages,
                "total_chars": total_chars,
                "total_words": total_words,
                "replacement_char_count": replacement_chars,
                "broken_hyphen_count": broken_hyphens,
                "repeated_headers_ge3": rep_headers,
                "repeated_footers_ge3": rep_footers,
                "two_column_detected": is_two_col,
            },
            "structural_parsing": {
                "num_recognized_sections": len(sec_names_ordered),
                "recognized_sections": sec_names_ordered,
                "has_abstract": "abstract" in sec_names_ordered,
                "has_conclusion": "conclusion" in sec_names_ordered,
                "has_appendix": "appendix" in sec_names_ordered,
                "figure_captions_count": len(fig_captions),
                "table_captions_count": len(tbl_captions),
                "equation_marker_count": eq_markers,
                "multipanel_marker_count": multipanel_markers,
            },
            "chunking": {
                "chunk_size_words": CHUNK_SIZE,
                "chunk_overlap_words": CHUNK_OVERLAP,
                "total_chunks": len(chunks),
                "chunks_per_section": chunks_per_sec,
                "avg_words_per_chunk": round(sum(chunk_word_lens) / len(chunks), 2) if chunks else 0.0,
                "max_words_per_chunk": max(chunk_word_lens) if chunk_word_lens else 0,
                "bge_tokens_min": min(bge_tok_lens) if bge_tok_lens else 0,
                "bge_tokens_median": statistics.median(bge_tok_lens) if bge_tok_lens else 0,
                "bge_tokens_max": max(bge_tok_lens) if bge_tok_lens else 0,
                "chunks_exceeding_512_bge_tokens": gt_512,
                "dropped_short_chunks": dropped_short,
            },
            "visual_inspection_pages": inspected_pages,
        }
        print(f"Analyzed {cid}: pages={total_pages}, words={total_words}, secs={len(sec_names_ordered)}, chunks={len(chunks)}, >512tok={gt_512}")

    output = {
        "duplicate_audit": dup_audit,
        "candidates": papers_out,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {RESULTS_JSON_PATH}")
    return output


def main():
    parser = argparse.ArgumentParser(description="Synapse Benchmark Paper Shortlist Preflight (Item 10a).")
    parser.add_argument("--fetch", action="store_true", help="Fetch canonical arXiv metadata and download PDFs.")
    parser.add_argument("--analyze", action="store_true", help="Run offline extraction, chunking, and layout audit.")
    args = parser.parse_args()

    if not args.fetch and not args.analyze:
        parser.error("Specify --fetch and/or --analyze")
    if args.fetch:
        fetch_arxiv_metadata_and_pdfs()
    if args.analyze:
        analyze_candidates()


if __name__ == "__main__":
    main()
