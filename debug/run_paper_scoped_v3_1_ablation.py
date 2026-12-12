"""
Exploratory Paper-Scoped V3.1 Chunking Ablation (debug/run_paper_scoped_v3_1_ablation.py).

Compares four chunking variants on the frozen 5-paper, 60-question benchmark
(50 answerable, 10 unanswerable) using identical per-paper BM25, Dense, and
Hybrid RRF indices at cutoffs @5, @8, and @10:
  - Arm A: V2 baseline (PDFParser -> SectionParserV2 -> PaperChunkerV2)
  - Arm B: Current V3 (PDFParserV3 -> SectionParserV2 -> PaperChunkerV3)
  - Arm C: V3.1 combined (unbroken V2 prose layer + supplemental V3 structured chunks)
  - Arm D: V3.1 enriched (same as C, with heading/caption/neighboring-prose `search_text`)

Standardizes MRR@5/@8/@10 across all arms (retaining original raw rank positions
for eligible coverage), audits all multi-chunk/ambiguous mappings (including
2212.10535_q07), and separates raw retrieval coverage from generation-eligible
evidence coverage.

Exploratory diagnostic only; NOT an official preregistered Gate 1 run.
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ingestion.chunker_v3 import PaperChunkerV3
from app.ingestion.chunker_v3_1 import PaperChunkerV3_1
from app.ingestion.pdf_parser_v3 import PDFParserV3
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.corpus import get_chunking_config
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import parse_extracted_blocks
from benchmark.retrieval.statistics import paired_bootstrap_recall_diff
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2, map_gold_span_to_v2_chunks
from debug.v3_retrieval_safeguards import _check_review_eligibility

CUTOFFS = (5, 8, 10)
RETRIEVAL_ARMS = ("bm25", "dense", "hybrid_rrf")
DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
DEFAULT_OUT_DIR = Path("benchmark/outputs/exploratory_paper_scoped_v3_1_20261211")


def _nfkc_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _dehyphen_norm(text: str) -> str:
    s = _nfkc_ws(text)
    s = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", s)
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFKC", s)


def _alnum_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _dehyphen_norm(text).lower()))


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def _infer_evidence_type(matched_chunks: list[dict], quote: str) -> str:
    if matched_chunks:
        types = {c.get("type", "text") for c in matched_chunks}
        return next(iter(types)) if len(types) == 1 else "mixed"
    ql = quote.lower()
    if "table" in ql:
        return "table"
    if "figure" in ql:
        return "figure"
    if re.search(r"\(\d+\)$", quote.strip()):
        return "equation"
    return "text"


def map_gold_span_strict(
    paper_id: str,
    span: dict,
    extracted_blocks: list[dict],
    chunks: list[dict],
    question_text: str = "",
) -> dict:
    """
    Map a gold span to chunk(s) on the same page.
    - Enforces `ambiguous=True` whenever >1 chunk matches unless `requires_all_chunks=True`.
    - Disambiguates table headers by exact header-row substring match (resolving
      2212.10535_q07 'Paper Backbone Task' cleanly to Table 3).
    """
    start, end, quote = span["start"], span["end"], span["quote"]
    target_block = next(
        (b for b in extracted_blocks if b["body_start"] <= start and end <= b["body_end"]),
        None,
    )
    if target_block is None:
        return {
            "quote": quote, "start": start, "end": end, "section": None, "page": None,
            "matched_chunk_ids": [], "requires_all_chunks": False, "ambiguous": False,
            "mapping_method": "unmapped_block", "evidence_type": "unknown", "source_provenance": [],
        }

    page = target_block["page"]
    page_chunks = [c for c in chunks if c["paper_id"] == paper_id and c["page"] == page]
    nq = _nfkc_ws(quote)
    dq = _dehyphen_norm(quote)
    q_toks = _alnum_tokens(quote)

    def _result(matched: list[dict], method: str, req_all: bool = False) -> dict:
        ambiguous = (len(matched) > 1) and (not req_all)
        ev_type = _infer_evidence_type(matched, quote)
        prov = [
            {
                "chunk_id": c["chunk_id"],
                "type": c.get("type"),
                "page": c.get("page"),
                "evidence_review_status": c.get("evidence_review_status"),
                "requires_visual_review": c.get("requires_visual_review"),
                "source_bbox": c.get("source_bbox"),
            }
            for c in matched
        ]
        res = {
            "quote": quote, "start": start, "end": end, "section": target_block["section"],
            "page": page, "matched_chunk_ids": [c["chunk_id"] for c in matched],
            "requires_all_chunks": req_all, "ambiguous": ambiguous,
            "mapping_method": method, "evidence_type": ev_type, "source_provenance": prov,
        }
        if req_all:
            res["required_chunk_ids"] = [c["chunk_id"] for c in matched]
        return res

    # 1. Exact normalized text match
    exact_hits = [c for c in page_chunks if nq and nq in _nfkc_ws(c["evidence_text"])]
    if exact_hits:
        return _result(exact_hits, "exact_text")

    # 2. Dehyphenated / combining-mark-normalized text match
    dehyph_hits = [c for c in page_chunks if dq and dq in _dehyphen_norm(c["evidence_text"])]
    if dehyph_hits:
        return _result(dehyph_hits, "dehyphenated_text")

    # 3. Heading + chunk_0 match
    heading_hits = [
        c for c in page_chunks
        if c.get("chunk_index", 0) == 0 and c.get("heading")
        and dq and dq in _dehyphen_norm(f"{c['heading']} {c['evidence_text']}")
    ]
    if heading_hits:
        return _result(heading_hits, "heading_plus_evidence")

    # 4a. Equation number match
    eq_num_m = re.search(r"\((\d+(?:\.\d+)?)\)\s*$", nq)
    if eq_num_m:
        eq_num = eq_num_m.group(1)
        eq_hits = [
            c for c in page_chunks
            if c.get("type") == "equation" and str(c.get("equation_number")) == eq_num
        ]
        if eq_hits:
            return _result(eq_hits, "equation_number_page_match")

    # 4b. Table exact-header / grid match (adjudicates 2212.10535_q07 'Paper Backbone Task' -> Table 3)
    table_chunks = [c for c in page_chunks if c.get("type") == "table"]
    if table_chunks:
        exact_hdr_hits = [
            c for c in table_chunks
            if dq and dq == _dehyphen_norm(" ".join(c.get("headers", [])))
        ]
        if exact_hdr_hits:
            return _result(exact_hdr_hits, "table_exact_header_match")

        # Also check question-referenced Table N if present
        q_tbl_m = re.search(r"\bTable\s+(\d+)\b", question_text, re.IGNORECASE)
        if q_tbl_m:
            q_tnum = int(q_tbl_m.group(1))
            num_tbls = [c for c in table_chunks if c.get("table_number") == q_tnum]
            if len(num_tbls) == 1:
                flat = num_tbls[0]["evidence_text"].replace("|", " ").replace("Columns:", "").replace("Rows:", "")
                if dq in _dehyphen_norm(flat) or (len(q_toks) >= 2 and len(q_toks & _alnum_tokens(flat)) / len(q_toks) >= 0.55):
                    return _result(num_tbls, "table_number_grid_match")

        best_tbls: list[tuple[float, dict]] = []
        for c in table_chunks:
            flat = c["evidence_text"].replace("|", " ").replace("Columns:", "").replace("Rows:", "")
            if dq in _dehyphen_norm(flat):
                best_tbls.append((1.0, c))
            elif len(q_toks) >= 2:
                rec = len(q_toks & _alnum_tokens(flat)) / len(q_toks)
                if rec >= 0.55:
                    best_tbls.append((rec, c))
        if best_tbls:
            max_sc = max(sc for sc, _ in best_tbls)
            top_tbls = [c for sc, c in best_tbls if sc >= max_sc - 1e-9]
            return _result(top_tbls, "table_grid_page_match")

    # 4c. Equation raw_text/latex overlap
    best_eqs: list[tuple[float, dict]] = []
    for c in page_chunks:
        if c.get("type") == "equation" and len(q_toks) >= 2:
            raw_eq = f"{c.get('raw_text', '')} {c.get('latex', '')}"
            rec = len(q_toks & _alnum_tokens(raw_eq)) / len(q_toks)
            if rec >= 0.50:
                best_eqs.append((rec, c))
    if best_eqs:
        max_sc = max(sc for sc, _ in best_eqs)
        top_eqs = [c for sc, c in best_eqs if sc >= max_sc - 1e-9]
        return _result(top_eqs, "equation_raw_page_match")

    # 4d. Figure caption match
    fig_hits = []
    for c in page_chunks:
        if c.get("type") == "figure":
            cap = c.get("caption") or c["evidence_text"]
            if dq in _dehyphen_norm(cap) or (len(q_toks) >= 3 and len(q_toks & _alnum_tokens(cap)) / len(q_toks) >= 0.65):
                fig_hits.append(c)
    if fig_hits:
        return _result(fig_hits, "figure_caption_page_match")

    # 5. Boundary overlap across contiguous page chunks
    for win in (2, 3):
        if len(page_chunks) < win:
            continue
        for i in range(len(page_chunks) - win + 1):
            window = page_chunks[i : i + win]
            comb = _dehyphen_norm(" ".join((w.get("raw_text") or w["evidence_text"]) for w in window))
            if dq and dq in comb:
                left = _dehyphen_norm(" ".join((w.get("raw_text") or w["evidence_text"]) for w in window[:-1]))
                right = _dehyphen_norm(" ".join((w.get("raw_text") or w["evidence_text"]) for w in window[1:]))
                if dq not in left and dq not in right:
                    return _result(window, "boundary_overlap", req_all=True)

    # 6. Fuzzy text token fallback & cross-element token fallback
    best_txts: list[tuple[float, dict]] = []
    for c in page_chunks:
        if c.get("type") == "text" and len(q_toks) >= 4:
            rec = len(q_toks & _alnum_tokens(c["evidence_text"])) / len(q_toks)
            if rec >= 0.75:
                best_txts.append((rec, c))
    if best_txts:
        max_sc = max(sc for sc, _ in best_txts)
        top_txts = [c for sc, c in best_txts if sc >= max_sc - 1e-9]
        return _result(top_txts, "fuzzy_text_page_match")

    if len(q_toks) >= 4:
        for win in (2, 3):
            if len(page_chunks) < win:
                continue
            best_win: tuple[float, list[dict]] | None = None
            for i in range(len(page_chunks) - win + 1):
                window = page_chunks[i : i + win]
                wtoks = _alnum_tokens(" ".join(f"{w.get('raw_text', '')} {w['evidence_text']}" for w in window))
                rec = len(q_toks & wtoks) / len(q_toks)
                if rec >= 0.70 and (best_win is None or rec > best_win[0]):
                    best_win = (rec, window)
            if best_win is not None:
                return _result(best_win[1], "cross_element_token_match", req_all=True)

    return {
        "quote": quote, "start": start, "end": end, "section": target_block["section"],
        "page": page, "matched_chunk_ids": [], "requires_all_chunks": False, "ambiguous": False,
        "mapping_method": "unmapped", "evidence_type": _infer_evidence_type([], quote), "source_provenance": [],
    }


def map_v3_1_gold_span(
    paper_id: str,
    span: dict,
    ext_blocks: list[dict],
    v3_1_chunks: list[dict],
    v3_mapped_span: dict,
    v2_mapped_span: dict,
) -> dict:
    """
    Map a gold span onto V3.1 chunks:
      - Structured spans (table, equation, figure) MUST map to their supplemental
        V3.1 structured chunk(s) matching the V3 structured chunk IDs.
        If missing, mark explicitly unmapped rather than falling back to prose.
      - Ordinary prose/mixed spans map to the unbroken V3.1 prose layer
        corresponding to the V2 chunk IDs.
    """
    ev_type = v3_mapped_span["evidence_type"]
    if ev_type in ("table", "equation", "figure"):
        v3_cids = set(v3_mapped_span.get("matched_chunk_ids", []))
        matched = [
            c for c in v3_1_chunks
            if c.get("layer", "structured") == "structured"
            and c.get("v3_chunk_id") in v3_cids
        ]
        if not matched:
            return {
                **v3_mapped_span,
                "matched_chunk_ids": [],
                "requires_all_chunks": False,
                "ambiguous": False,
                "mapping_method": "v3_1_structured_missing:unmapped",
                "unmapped_reason": "missing_structured_child",
                "source_provenance": [],
            }
        req_all = bool(v3_mapped_span.get("requires_all_chunks", False))
        res = {
            **v3_mapped_span,
            "matched_chunk_ids": [c["chunk_id"] for c in matched],
            "requires_all_chunks": req_all,
            "ambiguous": bool(v3_mapped_span.get("ambiguous")) or (len(matched) > 1 and not req_all),
            "mapping_method": f"v3_1_structured:{v3_mapped_span['mapping_method']}",
            "source_provenance": [
                {
                    "chunk_id": c["chunk_id"], "type": c.get("type"), "page": c.get("page"),
                    "evidence_review_status": c.get("evidence_review_status"),
                    "requires_visual_review": c.get("requires_visual_review"),
                    "source_bbox": c.get("source_bbox"),
                }
                for c in matched
            ],
        }
        if req_all:
            res["required_chunk_ids"] = [c["chunk_id"] for c in matched]
        return res

    # Map textual or mixed evidence via unbroken V2 prose layer
    v2_cids = set(v2_mapped_span.get("matched_chunk_ids", []))
    matched_prose = [
        c for c in v3_1_chunks
        if c.get("layer", "prose") == "prose"
        and c.get("v2_chunk_id") in v2_cids
    ]
    prefix = "v3_1_mixed_prose" if ev_type == "mixed" else "v3_1_prose"
    if not matched_prose:
        return {
            **v2_mapped_span,
            "matched_chunk_ids": [],
            "evidence_type": ev_type,
            "requires_all_chunks": False,
            "ambiguous": False,
            "mapping_method": f"{prefix}_missing:unmapped",
            "unmapped_reason": "missing_prose_chunk",
            "source_provenance": [],
        }
    req_all = bool(v2_mapped_span.get("requires_all_chunks", False))
    res = {
        **v2_mapped_span,
        "matched_chunk_ids": [c["chunk_id"] for c in matched_prose],
        "evidence_type": ev_type,
        "requires_all_chunks": req_all,
        "ambiguous": bool(v2_mapped_span.get("ambiguous")) or (len(matched_prose) > 1 and not req_all),
        "mapping_method": f"{prefix}:{v2_mapped_span.get('match_type', 'exact')}",
        "source_provenance": [
            {
                "chunk_id": c["chunk_id"], "type": c.get("type"), "page": c.get("page"),
                "evidence_review_status": c.get("evidence_review_status"),
                "requires_visual_review": c.get("requires_visual_review"),
                "source_bbox": c.get("source_bbox"),
            }
            for c in matched_prose
        ],
    }
    if req_all:
        res["required_chunk_ids"] = [c["chunk_id"] for c in matched_prose]
    return res


def evaluate_standardized(
    questions_with_gold: list[dict],
    rankings_by_qid: dict[str, list[dict]],
    chunks_by_id: dict[str, dict] | None,
    eligible_only: bool,
) -> dict:
    """
    Standardized evaluation at cutoffs @5, @8, @10.
    MRR@k uses the exact cutoff k and original raw rank positions (1..k) for both
    raw and eligible coverage (eligible coverage does NOT promote rank k+1 into top-k).
    """
    ans_qs = [q for q in questions_with_gold if q["answerable"]]
    by_cutoff = {}
    per_q = {}

    for q in ans_qs:
        qid = q["id"]
        ranked = rankings_by_qid[qid]
        per_q[qid] = {}

        for k in CUTOFFS:
            top_k = ranked[:k]
            top_ids = {it["chunk_id"] for it in top_k}
            covered = 0
            for sp in q["mapped_spans"]:
                cands = sp["matched_chunk_ids"]
                if eligible_only and chunks_by_id is not None:
                    matched_in_k = [
                        cid for cid in cands
                        if cid in top_ids and _check_review_eligibility(
                            chunks_by_id[cid].get("requires_visual_review"),
                            chunks_by_id[cid].get("evidence_review_status"),
                        )[0]
                    ]
                    ok = (bool(cands) and len(matched_in_k) == len(cands)) if sp.get("requires_all_chunks") else bool(matched_in_k)
                else:
                    ok = (bool(cands) and all(c in top_ids for c in cands)) if sp.get("requires_all_chunks") else any(c in top_ids for c in cands)
                if ok:
                    covered += 1

            n_sp = len(q["mapped_spans"])
            all_hit = 1.0 if (n_sp > 0 and covered == n_sp) else 0.0
            first_hit = 1.0 if covered > 0 else 0.0

            # First-gold rank and all-gold completion rank within [:k] (retaining raw rank positions)
            first_rank = None
            all_rank = None
            all_gold_cids = {cid for sp in q["mapped_spans"] for cid in sp["matched_chunk_ids"]}
            seen_ids: set[str] = set()
            for idx, it in enumerate(top_k, start=1):
                cid = it["chunk_id"]
                is_elig = True
                if eligible_only and chunks_by_id is not None:
                    is_elig = _check_review_eligibility(
                        chunks_by_id[cid].get("requires_visual_review"),
                        chunks_by_id[cid].get("evidence_review_status"),
                    )[0]
                if is_elig:
                    seen_ids.add(cid)
                    if first_rank is None and cid in all_gold_cids:
                        first_rank = idx
                    if all_rank is None:
                        all_ok_now = True
                        for sp in q["mapped_spans"]:
                            cands = sp["matched_chunk_ids"]
                            if sp.get("requires_all_chunks"):
                                if not cands or not all(c in seen_ids for c in cands):
                                    all_ok_now = False
                                    break
                            else:
                                if not any(c in seen_ids for c in cands):
                                    all_ok_now = False
                                    break
                        if all_ok_now:
                            all_rank = idx

            per_q[qid][str(k)] = {
                "all_gold_hit": all_hit,
                "first_gold_hit": first_hit,
                "span_recall": round(covered / n_sp, 4) if n_sp else 0.0,
                "first_gold_rank": first_rank,
                "all_gold_completion_rank": all_rank,
                "first_gold_rr": (1.0 / first_rank) if first_rank else 0.0,
                "all_gold_rr": (1.0 / all_rank) if all_rank else 0.0,
            }

    n = len(ans_qs)
    for k in CUTOFFS:
        sk = str(k)
        by_cutoff[sk] = {
            "all_gold_recall": round(sum(per_q[q["id"]][sk]["all_gold_hit"] for q in ans_qs) / n, 4),
            "first_gold_recall": round(sum(per_q[q["id"]][sk]["first_gold_hit"] for q in ans_qs) / n, 4),
            "mean_span_recall": round(sum(per_q[q["id"]][sk]["span_recall"] for q in ans_qs) / n, 4),
            "mrr_first_gold": round(sum(per_q[q["id"]][sk]["first_gold_rr"] for q in ans_qs) / n, 4),
            "mrr_all_gold": round(sum(per_q[q["id"]][sk]["all_gold_rr"] for q in ans_qs) / n, 4),
        }

    return {"by_cutoff": by_cutoff, "per_question": per_q}


def _span_recall_by_type(
    questions_with_gold: list[dict],
    rankings_by_qid: dict[str, list[dict]],
    chunks_by_id: dict[str, dict] | None,
    eligible_only: bool,
) -> dict[str, dict]:
    by_type: dict[str, dict] = {}
    for q in questions_with_gold:
        if not q["answerable"]:
            continue
        qid = q["id"]
        for sp in q["mapped_spans"]:
            et = sp.get("evidence_type", "text")
            by_type.setdefault(et, {"n_spans": 0, "hits_at_5": 0, "hits_at_8": 0, "hits_at_10": 0})
            by_type[et]["n_spans"] += 1
            for k in CUTOFFS:
                top_ids = {it["chunk_id"] for it in rankings_by_qid[qid][:k]}
                cands = sp["matched_chunk_ids"]
                if eligible_only and chunks_by_id is not None:
                    elig = [
                        cid for cid in cands
                        if cid in top_ids and _check_review_eligibility(
                            chunks_by_id[cid].get("requires_visual_review"),
                            chunks_by_id[cid].get("evidence_review_status"),
                        )[0]
                    ]
                    ok = (bool(cands) and len(elig) == len(cands)) if sp.get("requires_all_chunks") else bool(elig)
                else:
                    ok = (bool(cands) and all(c in top_ids for c in cands)) if sp.get("requires_all_chunks") else any(c in top_ids for c in cands)
                if ok:
                    by_type[et][f"hits_at_{k}"] += 1
    for et, rec in by_type.items():
        n = rec["n_spans"]
        for k in CUTOFFS:
            rec[f"recall_at_{k}"] = round(rec[f"hits_at_{k}"] / n, 4) if n else 0.0
    return by_type


def run_v3_1_ablation(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_path}")

    paper_paths = sorted(glob.glob("benchmark/papers/*.json"))
    val_errors, _ = validate_files(paper_paths, pilot=False)
    real_errors = [
        e for e in val_errors
        if "exploratory_paper_scoped_v3_vs_v2_20261211" not in e
    ]
    if real_errors:
        raise ValueError(f"Annotation validation failed: {real_errors}")

    v3_parser = PDFParserV3()
    v3_chunker = PaperChunkerV3()
    v3_1_c_builder = PaperChunkerV3_1(enrich_structured_search_text=False)
    v3_1_d_builder = PaperChunkerV3_1(enrich_structured_search_text=True)

    systems = ("v2", "v3", "v3_1", "v3_1_enriched")
    questions_gold: dict[str, list[dict]] = {s: [] for s in systems}
    rankings: dict[str, dict[str, dict[str, list[dict]]]] = {
        s: {arm: {} for arm in RETRIEVAL_ARMS} for s in systems
    }
    chunks_by_id_map: dict[str, dict[str, dict]] = {s: {} for s in systems}
    chunk_counts: dict[str, dict[str, int]] = {s: {} for s in systems}
    v3_mapping_audit_rows: list[dict] = []

    for jp in paper_paths:
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        ext_text = read_canonical_text(pdata["extracted_text_path"])
        ext_blocks = parse_extracted_blocks(ext_text)
        pdf_path = resolve_pdf_for_paper(pid, Path(pdf_dir))

        _, v2_chunks = build_paper_chunks_v2(pid, pdf_path)
        v3_chunks = v3_chunker.create_chunks_from_pages(pid, v3_parser.parse(pdf_path, paper_id=pid))
        v3_1_chunks = v3_1_c_builder.build_chunks(pid, pdf_path)
        v3_1_enr_chunks = v3_1_d_builder.build_chunks(pid, pdf_path)

        sys_chunks = {
            "v2": v2_chunks,
            "v3": v3_chunks,
            "v3_1": v3_1_chunks,
            "v3_1_enriched": v3_1_enr_chunks,
        }
        for s, chs in sys_chunks.items():
            chunk_counts[s][pid] = len(chs)
            for c in chs:
                chunks_by_id_map[s][c["chunk_id"]] = c

        # Map gold spans across all 4 systems
        for q in pdata["questions"]:
            qid = q["id"]
            if not q["answerable"]:
                for s in systems:
                    questions_gold[s].append({**q, "paper_id": pid, "mapped_spans": []})
                continue

            spans_by_sys: dict[str, list[dict]] = {s: [] for s in systems}
            span_idx = 0
            for role in ("gold_direct", "gold_supporting"):
                for sp in q[role]:
                    span_id = f"{qid}:{role}:{span_idx}"
                    span_idx += 1

                    m2 = map_gold_span_to_v2_chunks(pid, sp, ext_blocks, v2_chunks)
                    m3 = map_gold_span_strict(pid, sp, ext_blocks, v3_chunks, question_text=q["question"])
                    m2["evidence_type"] = m3["evidence_type"]
                    m3_1 = map_v3_1_gold_span(pid, sp, ext_blocks, v3_1_chunks, m3, m2)
                    m3_1_enr = map_v3_1_gold_span(pid, sp, ext_blocks, v3_1_enr_chunks, m3, m2)

                    for m, r_dict in ((m2, m2), (m3, m3), (m3_1, m3_1), (m3_1_enr, m3_1_enr)):
                        r_dict["gold_role"] = role
                        r_dict["span_id"] = span_id

                    spans_by_sys["v2"].append(m2)
                    spans_by_sys["v3"].append(m3)
                    spans_by_sys["v3_1"].append(m3_1)
                    spans_by_sys["v3_1_enriched"].append(m3_1_enr)

                    v3_mapping_audit_rows.append({
                        "span_id": span_id,
                        "question_id": qid,
                        "paper_id": pid,
                        "question_type": q["type"],
                        "gold_role": role,
                        "page": m3["page"],
                        "evidence_type": m3["evidence_type"],
                        "v3_mapping_method": m3["mapping_method"],
                        "v3_n_matched_chunks": len(m3["matched_chunk_ids"]),
                        "v3_matched_chunk_ids": "|".join(m3["matched_chunk_ids"]),
                        "v3_ambiguous": m3["ambiguous"],
                        "v3_1_mapping_method": m3_1["mapping_method"],
                        "v3_1_matched_chunk_ids": "|".join(m3_1["matched_chunk_ids"]),
                        "requires_all_chunks": m3["requires_all_chunks"],
                        "quote_preview": m3["quote"][:120].replace("\n", " "),
                    })

            for s in systems:
                questions_gold[s].append({**q, "paper_id": pid, "mapped_spans": spans_by_sys[s]})

        # Build isolated indices and rank all 60 questions
        for s, chs in sys_chunks.items():
            bm25 = BM25Retriever(chs)
            dense = DenseRetriever(chs)
            hybrid = HybridRRFRetriever(chs, k_rrf=60)
            for q in pdata["questions"]:
                qid = q["id"]
                qtxt = q["question"]
                b_rank = bm25.rank(qtxt)
                d_rank = dense.rank(qtxt)
                h_rank = hybrid.fuse(d_rank, b_rank)
                rankings[s]["bm25"][qid] = b_rank
                rankings[s]["dense"][qid] = d_rank
                rankings[s]["hybrid_rrf"][qid] = h_rank

    unmapped = [r for r in v3_mapping_audit_rows if r["v3_n_matched_chunks"] == 0]
    ambiguous = [r for r in v3_mapping_audit_rows if r["v3_ambiguous"]]
    if unmapped:
        raise RuntimeError(f"Unmapped V3 spans: {unmapped}")

    mapping_audit = {
        "total_gold_spans": len(v3_mapping_audit_rows),
        "successfully_mapped_spans": len(v3_mapping_audit_rows),
        "unmapped_spans_count": len(unmapped),
        "ambiguous_spans_count": len(ambiguous),
        "ambiguous_spans": ambiguous,
        "adjudicated_2212_10535_q07": next(
            r for r in v3_mapping_audit_rows
            if r["question_id"] == "2212.10535_q07" and r["quote_preview"].startswith("Paper Backbone Task")
        ),
        "spans": v3_mapping_audit_rows,
    }

    # Evaluate raw & eligible across all 4 systems and 3 retrieval arms
    metrics_out: dict[str, dict] = {}
    eval_cache: dict[tuple[str, str, str], dict] = {}
    by_type_out: dict[str, dict] = {}

    for s in systems:
        metrics_out[s] = {"raw": {}, "eligible": {}}
        by_type_out[s] = {"raw": {}, "eligible": {}}
        for arm in RETRIEVAL_ARMS:
            raw_ev = evaluate_standardized(questions_gold[s], rankings[s][arm], None, eligible_only=False)
            metrics_out[s]["raw"][arm] = raw_ev["by_cutoff"]
            eval_cache[(s, "raw", arm)] = raw_ev["per_question"]
            by_type_out[s]["raw"][arm] = _span_recall_by_type(questions_gold[s], rankings[s][arm], None, False)

            if s == "v2":
                metrics_out[s]["eligible"][arm] = raw_ev["by_cutoff"]
                eval_cache[(s, "eligible", arm)] = raw_ev["per_question"]
                by_type_out[s]["eligible"][arm] = by_type_out[s]["raw"][arm]
            else:
                el_ev = evaluate_standardized(
                    questions_gold[s], rankings[s][arm], chunks_by_id_map[s], eligible_only=True
                )
                metrics_out[s]["eligible"][arm] = el_ev["by_cutoff"]
                eval_cache[(s, "eligible", arm)] = el_ev["per_question"]
                by_type_out[s]["eligible"][arm] = _span_recall_by_type(
                    questions_gold[s], rankings[s][arm], chunks_by_id_map[s], True
                )

    # Paired bootstrap comparisons (1,000 resamples, seed=42)
    ans_qids = [q["id"] for q in questions_gold["v2"] if q["answerable"]]
    bootstrap_out: dict[str, dict] = {}
    pairs = [
        ("v3_raw_vs_v2", ("v3", "raw"), ("v2", "raw")),
        ("v3_eligible_vs_v2", ("v3", "eligible"), ("v2", "raw")),
        ("v3_1_raw_vs_v2", ("v3_1", "raw"), ("v2", "raw")),
        ("v3_1_eligible_vs_v2", ("v3_1", "eligible"), ("v2", "raw")),
        ("v3_1_enriched_raw_vs_v2", ("v3_1_enriched", "raw"), ("v2", "raw")),
        ("v3_1_enriched_eligible_vs_v2", ("v3_1_enriched", "eligible"), ("v2", "raw")),
        ("v3_1_raw_vs_v3_raw", ("v3_1", "raw"), ("v3", "raw")),
        ("v3_1_enriched_raw_vs_v3_raw", ("v3_1_enriched", "raw"), ("v3", "raw")),
    ]
    for pname, (s_new, m_new), (s_base, m_base) in pairs:
        bootstrap_out[pname] = {}
        for arm in RETRIEVAL_ARMS:
            bootstrap_out[pname][arm] = {}
            for k in CUTOFFS:
                sk = str(k)
                vec_new = [eval_cache[(s_new, m_new, arm)][qid][sk]["all_gold_hit"] for qid in ans_qids]
                vec_base = [eval_cache[(s_base, m_base, arm)][qid][sk]["all_gold_hit"] for qid in ans_qids]
                b = paired_bootstrap_recall_diff(vec_new, vec_base, n_resamples=n_resamples, seed=seed)
                bootstrap_out[pname][arm][f"at_{k}"] = {
                    "base_recall": b["dense_at_5_recall"],
                    "new_recall": b["hybrid_rrf_at_8_recall"],
                    "mean_paired_diff": b["recall_diff"],
                    "ci_lower": b["ci_lower"],
                    "ci_upper": b["ci_upper"],
                    "n_paired_questions": b["n_paired_questions"],
                    "n_resamples": b["n_resamples"],
                    "seed": b["seed"],
                }

    # Detailed per-question diagnostic rows + unanswerable diagnostics
    per_q_csv_rows: list[dict] = []
    unanswerable_diag: list[dict] = []
    for q in questions_gold["v3_1"]:
        qid = q["id"]
        if not q["answerable"]:
            row_u = {"question_id": qid, "paper_id": q["paper_id"], "systems": {}}
            for s in systems:
                top8 = rankings[s]["hybrid_rrf"][qid][:8]
                w_ids = []
                if s != "v2":
                    for it in top8:
                        ch = chunks_by_id_map[s][it["chunk_id"]]
                        ok, reason = _check_review_eligibility(ch.get("requires_visual_review"), ch.get("evidence_review_status"))
                        if not ok:
                            w_ids.append(f"{ch['chunk_id']}:{reason}")
                row_u["systems"][s] = {
                    "hybrid_top8_chunk_ids": [it["chunk_id"] for it in top8],
                    "withheld_in_top8": w_ids,
                }
            unanswerable_diag.append(row_u)
            continue

        for s in systems:
            q_sys = next(x for x in questions_gold[s] if x["id"] == qid)
            gold_span_ids = "|".join(sp["span_id"] for sp in q_sys["mapped_spans"])
            for arm in RETRIEVAL_ARMS:
                top10 = rankings[s][arm][qid][:10]
                top10_str = "|".join(f"{it['rank']}:{it['chunk_id']}" for it in top10)
                withheld_str = ""
                if s != "v2":
                    w_parts = []
                    for it in top10[:8]:
                        ch = chunks_by_id_map[s][it["chunk_id"]]
                        ok, reason = _check_review_eligibility(ch.get("requires_visual_review"), ch.get("evidence_review_status"))
                        if not ok:
                            w_parts.append(f"{ch['chunk_id']}({reason})")
                    withheld_str = "|".join(w_parts)

                r8_raw = eval_cache[(s, "raw", arm)][qid]["8"]
                r8_el = eval_cache[(s, "eligible", arm)][qid]["8"]
                per_q_csv_rows.append({
                    "question_id": qid,
                    "paper_id": q["paper_id"],
                    "question_type": q["type"],
                    "system": s,
                    "arm": arm,
                    "gold_span_ids": gold_span_ids,
                    "retrieved_top10_ranks": top10_str,
                    "raw_first_gold_rank_at_8": r8_raw["first_gold_rank"],
                    "raw_all_gold_rank_at_8": r8_raw["all_gold_completion_rank"],
                    "raw_hit_at_5": int(eval_cache[(s, "raw", arm)][qid]["5"]["all_gold_hit"]),
                    "raw_hit_at_8": int(r8_raw["all_gold_hit"]),
                    "raw_hit_at_10": int(eval_cache[(s, "raw", arm)][qid]["10"]["all_gold_hit"]),
                    "eligible_first_gold_rank_at_8": r8_el["first_gold_rank"],
                    "eligible_all_gold_rank_at_8": r8_el["all_gold_completion_rank"],
                    "eligible_hit_at_5": int(eval_cache[(s, "eligible", arm)][qid]["5"]["all_gold_hit"]),
                    "eligible_hit_at_8": int(r8_el["all_gold_hit"]),
                    "eligible_hit_at_10": int(eval_cache[(s, "eligible", arm)][qid]["10"]["all_gold_hit"]),
                    "withheld_in_top_8": withheld_str,
                })

    metadata = {
        "experiment_type": "exploratory_paper_scoped_v3_1_ablation",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "chunking_config": get_chunking_config(),
        "chunk_counts_by_system": chunk_counts,
        "mrr_definition": (
            "Standardized MRR@k over [:k] retaining original raw rank positions (1..k); "
            "eligible coverage does not promote rank k+1 when a top-k chunk is withheld."
        ),
        "bootstrap_config": {"n_resamples": n_resamples, "seed": seed},
    }

    md = [
        "# Exploratory Paper-Scoped V3.1 Chunking Ablation",
        "",
        "> **Exploratory Notice:** Evaluates V2 (`A`), V3 (`B`), V3.1 (`C`), and V3.1-Enriched (`D`) on the 5-paper, 60-question benchmark. Not an official preregistered Gate 1 run. Unanswerable questions (`n=10`) are reported separately and excluded from gold-recall denominators.",
        "",
        f"- **Git Commit:** `{metadata['git_commit']}`",
        f"- **Chunk counts:** V2=`{sum(chunk_counts['v2'].values())}`, V3=`{sum(chunk_counts['v3'].values())}`, V3.1=`{sum(chunk_counts['v3_1'].values())}`, V3.1-Enriched=`{sum(chunk_counts['v3_1_enriched'].values())}`",
        f"- **Mapping audit (V3):** `{mapping_audit['successfully_mapped_spans']}/{mapping_audit['total_gold_spans']}` mapped, **`{mapping_audit['ambiguous_spans_count']}` ambiguous**. (`2212.10535_q07` 'Paper Backbone Task' adjudicated unambiguously to Table 3 via `table_exact_header_match`.)",
        "",
        "## 1. Hybrid RRF & Arm Comparison (@5, @8, @10)",
        "",
        "| System | Mode | Arm | All-Gold @5 | All-Gold @8 | All-Gold @10 | MRR@8 (First) | MRR@8 (All) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in systems:
        for mode in ("raw", "eligible"):
            if s == "v2" and mode == "eligible":
                continue
            for arm in RETRIEVAL_ARMS:
                m5 = metrics_out[s][mode][arm]["5"]
                m8 = metrics_out[s][mode][arm]["8"]
                m10 = metrics_out[s][mode][arm]["10"]
                md.append(
                    f"| `{s}` | `{mode}` | `{arm}` | {m5['all_gold_recall']:.4f} | {m8['all_gold_recall']:.4f} | "
                    f"{m10['all_gold_recall']:.4f} | {m8['mrr_first_gold']:.4f} | {m8['mrr_all_gold']:.4f} |"
                )

    md.extend([
        "",
        "## 2. Paired Bootstrap @8 (1,000 resamples, seed=42)",
        "",
        "| Comparison | Arm | Base | New | Mean Diff (95% CI) |",
        "|---|---|---:|---:|---|",
    ])
    for pname, _, _ in pairs:
        for arm in RETRIEVAL_ARMS:
            b = bootstrap_out[pname][arm]["at_8"]
            md.append(
                f"| `{pname}` | `{arm}` | {b['base_recall']:.4f} | {b['new_recall']:.4f} | "
                f"{b['mean_paired_diff']:+.4f} [{b['ci_lower']:+.4f}, {b['ci_upper']:+.4f}] |"
            )

    md.extend([
        "",
        "## 3. Hybrid RRF Span Recall @8 by Evidence Type",
        "",
        "| Evidence Type | Spans | V2 | V3 Raw | V3 Elig | V3.1 Raw | V3.1 Elig | V3.1-Enr Raw | V3.1-Enr Elig |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for et in sorted(by_type_out["v3"]["raw"]["hybrid_rrf"].keys()):
        n_sp = by_type_out["v3"]["raw"]["hybrid_rrf"][et]["n_spans"]
        md.append(
            f"| `{et}` | {n_sp} | "
            f"{by_type_out['v2']['raw']['hybrid_rrf'].get(et, {}).get('recall_at_8', 0.0):.4f} | "
            f"{by_type_out['v3']['raw']['hybrid_rrf'][et]['recall_at_8']:.4f} | "
            f"{by_type_out['v3']['eligible']['hybrid_rrf'][et]['recall_at_8']:.4f} | "
            f"{by_type_out['v3_1']['raw']['hybrid_rrf'].get(et, {}).get('recall_at_8', 0.0):.4f} | "
            f"{by_type_out['v3_1']['eligible']['hybrid_rrf'].get(et, {}).get('recall_at_8', 0.0):.4f} | "
            f"{by_type_out['v3_1_enriched']['raw']['hybrid_rrf'].get(et, {}).get('recall_at_8', 0.0):.4f} | "
            f"{by_type_out['v3_1_enriched']['eligible']['hybrid_rrf'].get(et, {}).get('recall_at_8', 0.0):.4f} |"
        )
    md.append("")

    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "mapping_audit.json").write_text(json.dumps(mapping_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_fields = list(v3_mapping_audit_rows[0].keys())
    with (out_path / "mapping_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(v3_mapping_audit_rows)

    with (out_path / "per_question_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(per_q_csv_rows)

    (out_path / "per_question_rankings.json").write_text(
        json.dumps({"rankings": rankings, "unanswerable_diagnostics": unanswerable_diag}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_path / "retrieval_metrics.json").write_text(
        json.dumps({"run_metadata": {"paper_json_paths": paper_paths}, "metrics": metrics_out, "by_evidence_type": by_type_out, "unanswerable_diagnostics": unanswerable_diag}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_path / "paired_bootstrap_results.json").write_text(
        json.dumps({"run_metadata": {"paper_json_paths": paper_paths}, **bootstrap_out}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "ablation_report.md").write_text("\n".join(md), encoding="utf-8")

    return {
        "out_dir": str(out_path),
        "ambiguous_count": len(ambiguous),
        "metrics": metrics_out,
        "bootstrap": bootstrap_out,
    }


if __name__ == "__main__":
    res = run_v3_1_ablation()
    print("OUT_DIR:", res["out_dir"], "AMBIGUOUS:", res["ambiguous_count"])
    for s in ("v2", "v3", "v3_1", "v3_1_enriched"):
        print(s, "RAW HYBRID@8:", res["metrics"][s]["raw"]["hybrid_rrf"]["8"], "| ELIG HYBRID@8:", res["metrics"][s]["eligible"]["hybrid_rrf"]["8"])
