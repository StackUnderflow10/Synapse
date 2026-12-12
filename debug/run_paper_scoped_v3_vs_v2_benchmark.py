"""
Exploratory Paper-Scoped V3 vs V2 Retrieval Benchmark
(debug/run_paper_scoped_v3_vs_v2_benchmark.py).

Compares V2 (PDFParser -> SectionParserV2 -> PaperChunkerV2) against
V3 (PDFParserV3 -> SectionParserV2 -> PaperChunkerV3) on the frozen 5-paper,
60-question benchmark (50 answerable, 10 unanswerable) using identical
per-paper isolated BM25, Dense, and Hybrid RRF indices.

Measures BOTH:
  - Raw retrieval coverage (all V3 chunks indexed, including requires_visual_review)
  - Generation-eligible evidence coverage (excluding requires_visual_review and
    contradictory/invalid review metadata via V3 fail-closed eligibility checks)

This is an exploratory benchmark, NOT an official preregistered Gate 1 run.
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
from app.ingestion.pdf_parser_v3 import PDFParserV3
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.corpus import get_chunking_config
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import evaluate_gate1_arm, parse_extracted_blocks
from benchmark.retrieval.statistics import paired_bootstrap_recall_diff
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files
from debug.run_paper_scoped_gate1_v2 import (
    build_paper_chunks_v2,
    evaluate_v2_arm,
    map_gold_span_to_v2_chunks,
)
from debug.v3_retrieval_safeguards import _check_review_eligibility, measure_v3_review_flag_coverage

CUTOFFS = (1, 3, 5, 8, 10)
EVAL_CUTOFFS = (5, 8, 10)
DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
DEFAULT_OUT_DIR = Path("benchmark/outputs/exploratory_paper_scoped_v3_vs_v2_20261211")


def _nfkc_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _dehyphen_norm(text: str) -> str:
    s = _nfkc_ws(text)
    s = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", s)
    # Strip combining marks (e.g. U+0338 in negated equals) for text-matching fallback
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFKC", s)


def _alnum_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _dehyphen_norm(text).lower()))


def _git_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _infer_evidence_type(matched_chunks: list[dict], quote: str) -> str:
    if matched_chunks:
        types = {c.get("type", "text") for c in matched_chunks}
        if len(types) == 1:
            return next(iter(types))
        return "mixed"
    ql = quote.lower()
    if "table" in ql:
        return "table"
    if "figure" in ql:
        return "figure"
    if re.search(r"\(\d+\)$", quote.strip()):
        return "equation"
    return "text"


def map_gold_span_to_v3_chunks(
    paper_id: str,
    span: dict,
    extracted_blocks: list[dict],
    v3_chunks: list[dict],
) -> dict:
    """
    Map a global [start, end) gold span to V3 chunk(s) on the same PDF page,
    using exact/dehyphenated text matching for prose and page + grid/equation/caption
    correspondence for structured elements. Never silently discards unmapped spans.
    """
    start, end, quote = span["start"], span["end"], span["quote"]
    target_block = next(
        (b for b in extracted_blocks if b["body_start"] <= start and end <= b["body_end"]),
        None,
    )
    if target_block is None:
        return {
            "quote": quote,
            "start": start,
            "end": end,
            "section": None,
            "page": None,
            "matched_chunk_ids": [],
            "requires_all_chunks": False,
            "ambiguous": False,
            "mapping_method": "unmapped_block",
            "evidence_type": "unknown",
            "source_provenance": [],
        }

    page = target_block["page"]
    page_chunks = [c for c in v3_chunks if c["paper_id"] == paper_id and c["page"] == page]
    nq = _nfkc_ws(quote)
    dq = _dehyphen_norm(quote)
    q_toks = _alnum_tokens(quote)

    def _result(matched: list[dict], method: str, req_all: bool = False, ambiguous: bool = False) -> dict:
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
            "quote": quote,
            "start": start,
            "end": end,
            "section": target_block["section"],
            "page": page,
            "matched_chunk_ids": [c["chunk_id"] for c in matched],
            "requires_all_chunks": req_all,
            "ambiguous": ambiguous,
            "mapping_method": method,
            "evidence_type": ev_type,
            "source_provenance": prov,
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

    # 3. Heading + chunk_0 evidence match
    heading_hits = [
        c for c in page_chunks
        if c.get("chunk_index", 0) == 0
        and c.get("heading")
        and dq
        and dq in _dehyphen_norm(f"{c['heading']} {c['evidence_text']}")
    ]
    if heading_hits:
        return _result(heading_hits, "heading_plus_evidence", ambiguous=len(heading_hits) > 1)

    # 4. Structured element matching on the same page (tables, equations, figures)
    # 4a. Equations: match by explicit equation number "(N)" in quote or token overlap
    eq_num_m = re.search(r"\((\d+(?:\.\d+)?)\)\s*$", nq)
    if eq_num_m:
        eq_num = eq_num_m.group(1)
        eq_num_hits = [
            c for c in page_chunks
            if c.get("type") == "equation" and str(c.get("equation_number")) == eq_num
        ]
        if eq_num_hits:
            return _result(eq_num_hits, "equation_number_page_match")

    # 4b. Tables: strip pipe formatting and score token overlap
    best_table_hits: list[tuple[float, dict]] = []
    for c in page_chunks:
        if c.get("type") == "table":
            flat = c["evidence_text"].replace("|", " ").replace("Columns:", "").replace("Rows:", "")
            if dq in _dehyphen_norm(flat):
                best_table_hits.append((1.0, c))
            elif len(q_toks) >= 2:
                ctoks = _alnum_tokens(flat)
                rec = len(q_toks & ctoks) / len(q_toks)
                if rec >= 0.55:
                    best_table_hits.append((rec, c))
    if best_table_hits:
        max_sc = max(sc for sc, _ in best_table_hits)
        top_tbls = [c for sc, c in best_table_hits if sc >= max_sc - 1e-9]
        return _result(top_tbls, "table_grid_page_match", ambiguous=len(top_tbls) > 1)

    # 4c. Equations by raw_text / latex token overlap
    best_eq_hits: list[tuple[float, dict]] = []
    for c in page_chunks:
        if c.get("type") == "equation" and len(q_toks) >= 2:
            raw_eq = f"{c.get('raw_text', '')} {c.get('latex', '')}"
            rec = len(q_toks & _alnum_tokens(raw_eq)) / len(q_toks)
            if rec >= 0.50:
                best_eq_hits.append((rec, c))
    if best_eq_hits:
        max_sc = max(sc for sc, _ in best_eq_hits)
        top_eqs = [c for sc, c in best_eq_hits if sc >= max_sc - 1e-9]
        return _result(top_eqs, "equation_raw_page_match", ambiguous=len(top_eqs) > 1)

    # 4d. Figures by caption match
    fig_hits = []
    for c in page_chunks:
        if c.get("type") == "figure":
            cap = c.get("caption") or c["evidence_text"]
            if dq in _dehyphen_norm(cap) or (
                len(q_toks) >= 3 and len(q_toks & _alnum_tokens(cap)) / len(q_toks) >= 0.65
            ):
                fig_hits.append(c)
    if fig_hits:
        return _result(fig_hits, "figure_caption_page_match", ambiguous=len(fig_hits) > 1)

    # 5. Cross-chunk / boundary overlap within the same page (including text + equation neighbors)
    for win in (2, 3):
        if len(page_chunks) < win:
            continue
        for i in range(len(page_chunks) - win + 1):
            window = page_chunks[i : i + win]
            comb = _dehyphen_norm(" ".join(
                (w.get("raw_text") or w["evidence_text"]) for w in window
            ))
            if dq and dq in comb:
                left = _dehyphen_norm(" ".join((w.get("raw_text") or w["evidence_text"]) for w in window[:-1]))
                right = _dehyphen_norm(" ".join((w.get("raw_text") or w["evidence_text"]) for w in window[1:]))
                if dq not in left and dq not in right:
                    return _result(window, "boundary_overlap", req_all=True)

    # 6. Token-overlap fallback within page chunks (handles prose interrupted by math spans)
    best_txt_hits: list[tuple[float, dict]] = []
    for c in page_chunks:
        if c.get("type") == "text" and len(q_toks) >= 4:
            rec = len(q_toks & _alnum_tokens(c["evidence_text"])) / len(q_toks)
            if rec >= 0.75:
                best_txt_hits.append((rec, c))
    if best_txt_hits:
        max_sc = max(sc for sc, _ in best_txt_hits)
        top_txts = [c for sc, c in best_txt_hits if sc >= max_sc - 1e-9]
        return _result(top_txts, "fuzzy_text_page_match", ambiguous=len(top_txts) > 1)

    if len(q_toks) >= 4:
        for win in (2, 3):
            if len(page_chunks) < win:
                continue
            best_win: tuple[float, list[dict]] | None = None
            for i in range(len(page_chunks) - win + 1):
                window = page_chunks[i : i + win]
                wtoks = _alnum_tokens(" ".join(
                    f"{w.get('raw_text', '')} {w['evidence_text']}" for w in window
                ))
                rec = len(q_toks & wtoks) / len(q_toks)
                if rec >= 0.70 and (best_win is None or rec > best_win[0]):
                    best_win = (rec, window)
            if best_win is not None:
                return _result(best_win[1], "cross_element_token_match", req_all=True)

    return {
        "quote": quote,
        "start": start,
        "end": end,
        "section": target_block["section"],
        "page": page,
        "matched_chunk_ids": [],
        "requires_all_chunks": False,
        "ambiguous": False,
        "mapping_method": "unmapped",
        "evidence_type": _infer_evidence_type([], quote),
        "source_provenance": [],
    }


def _filter_rankings_to_eligible(
    rankings_by_qid: dict[str, list[dict]],
    chunks_by_id: dict[str, dict],
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """
    Filter ranked results at each cutoff to ONLY generation-eligible V3 chunks
    (requires_visual_review=False and status in {'verified', 'visually_verified'}).
    Returns (filtered_rankings_by_qid, per_question_withheld_diagnostics).
    """
    filtered: dict[str, list[dict]] = {}
    diag: dict[str, dict] = {}
    for qid, ranked in rankings_by_qid.items():
        elig_list = []
        withheld_by_k = {}
        for item in ranked:
            ch = chunks_by_id[item["chunk_id"]]
            ok, reason = _check_review_eligibility(
                ch.get("requires_visual_review"), ch.get("evidence_review_status")
            )
            if ok:
                elig_list.append({**item, "rank": len(elig_list) + 1})
        for k in EVAL_CUTOFFS:
            top_k = ranked[:k]
            w_items = []
            for it in top_k:
                ch = chunks_by_id[it["chunk_id"]]
                ok, reason = _check_review_eligibility(
                    ch.get("requires_visual_review"), ch.get("evidence_review_status")
                )
                if not ok:
                    w_items.append({
                        "chunk_id": ch["chunk_id"],
                        "type": ch.get("type"),
                        "reason": reason,
                    })
            withheld_by_k[str(k)] = w_items
        filtered[qid] = elig_list
        diag[qid] = withheld_by_k
    return filtered, diag


def _question_all_gold_hit_at_k(q: dict, ranked: list[dict], k: int) -> float:
    top_ids = {item["chunk_id"] for item in ranked[:k]}
    for sp in q["mapped_spans"]:
        cands = sp["matched_chunk_ids"]
        if sp.get("requires_all_chunks"):
            if not cands or not all(c in top_ids for c in cands):
                return 0.0
        else:
            if not any(c in top_ids for c in cands):
                return 0.0
    return 1.0


def _question_eligible_gold_hit_at_k(
    q: dict,
    raw_ranked: list[dict],
    chunks_by_id: dict[str, dict],
    k: int,
) -> float:
    """
    A question has generation-eligible gold coverage at cutoff k iff for every
    required gold span, a matching chunk appears in raw_ranked[:k] AND is
    generation-eligible (fail-closed review metadata check).
    """
    top_ids = {item["chunk_id"] for item in raw_ranked[:k]}
    for sp in q["mapped_spans"]:
        cands = sp["matched_chunk_ids"]
        elig_top_cands = [
            cid for cid in cands
            if cid in top_ids
            and _check_review_eligibility(
                chunks_by_id[cid].get("requires_visual_review"),
                chunks_by_id[cid].get("evidence_review_status"),
            )[0]
        ]
        if sp.get("requires_all_chunks"):
            if not cands or len(elig_top_cands) != len(cands):
                return 0.0
        else:
            if not elig_top_cands:
                return 0.0
    return 1.0


def _extract_cutoff_table(eval_res: dict) -> dict[str, dict]:
    agg = eval_res["aggregate"]
    out: dict[str, dict] = {}
    for k in CUTOFFS:
        key = f"@{k}"
        out[str(k)] = {
            "all_gold_recall": agg["all_gold_recall"][key],
            "first_gold_recall": agg["first_gold_recall"][key],
            "mean_span_recall": agg["mean_span_recall"][key],
            "mrr": agg["first_gold_mrr"],
            "all_gold_mrr": agg["all_gold_mrr"],
        }
    return out


def _evaluate_eligible_at_cutoffs(
    questions_with_gold: list[dict],
    raw_rankings: dict[str, list[dict]],
    chunks_by_id: dict[str, dict],
) -> dict:
    """
    Evaluate generation-eligible coverage at cutoffs using the fixed top-k raw
    retrieval window (a flagged chunk in top-k does NOT get replaced by rank k+1;
    it is withheld from the LLM).
    """
    ans_qs = [q for q in questions_with_gold if q["answerable"]]
    by_cutoff = {}
    for k in CUTOFFS:
        all_hits = []
        first_hits = []
        span_recalls = []
        rr_vals = []
        for q in ans_qs:
            top_ids = {item["chunk_id"] for item in raw_rankings[q["id"]][:k]}
            covered = 0
            for sp in q["mapped_spans"]:
                cands = sp["matched_chunk_ids"]
                elig_cands = [
                    cid for cid in cands
                    if cid in top_ids
                    and _check_review_eligibility(
                        chunks_by_id[cid].get("requires_visual_review"),
                        chunks_by_id[cid].get("evidence_review_status"),
                    )[0]
                ]
                if sp.get("requires_all_chunks"):
                    ok = bool(cands) and len(elig_cands) == len(cands)
                else:
                    ok = bool(elig_cands)
                if ok:
                    covered += 1
            n_sp = len(q["mapped_spans"])
            all_hits.append(1.0 if covered == n_sp else 0.0)
            first_hits.append(1.0 if covered > 0 else 0.0)
            span_recalls.append(covered / n_sp if n_sp else 0.0)

            # MRR: first rank <= k with an eligible gold chunk
            first_rr = 0.0
            all_gold_cids = {cid for sp in q["mapped_spans"] for cid in sp["matched_chunk_ids"]}
            for idx, item in enumerate(raw_rankings[q["id"]][:k], start=1):
                cid = item["chunk_id"]
                if cid in all_gold_cids and _check_review_eligibility(
                    chunks_by_id[cid].get("requires_visual_review"),
                    chunks_by_id[cid].get("evidence_review_status"),
                )[0]:
                    first_rr = 1.0 / idx
                    break
            rr_vals.append(first_rr)

        n = len(ans_qs)
        by_cutoff[str(k)] = {
            "all_gold_recall": round(sum(all_hits) / n, 4),
            "first_gold_recall": round(sum(first_hits) / n, 4),
            "mean_span_recall": round(sum(span_recalls) / n, 4),
            "mrr": round(sum(rr_vals) / n, 4),
        }
    return {"by_cutoff": by_cutoff, "n_answerable": len(ans_qs)}


def _span_recall_by_evidence_type(
    questions_with_gold: list[dict],
    raw_rankings: dict[str, list[dict]],
    chunks_by_id: dict[str, dict] | None,
    eligible_only: bool,
) -> dict[str, dict]:
    by_type: dict[str, dict] = {}
    for q in questions_with_gold:
        if not q["answerable"]:
            continue
        qid = q["id"]
        for sp in q["mapped_spans"]:
            etype = sp.get("evidence_type", "text")
            by_type.setdefault(etype, {"n_spans": 0, "hits_at_5": 0, "hits_at_8": 0, "hits_at_10": 0})
            by_type[etype]["n_spans"] += 1
            for k in EVAL_CUTOFFS:
                top_ids = {it["chunk_id"] for it in raw_rankings[qid][:k]}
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
                    by_type[etype][f"hits_at_{k}"] += 1

    for etype, rec in by_type.items():
        n = rec["n_spans"]
        for k in EVAL_CUTOFFS:
            rec[f"recall_at_{k}"] = round(rec[f"hits_at_{k}"] / n, 4) if n else 0.0
    return by_type


def run_v3_vs_v2_benchmark(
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
    if val_errors:
        raise ValueError(f"Annotation validation failed: {val_errors}")

    v3_parser = PDFParserV3()
    v3_chunker = PaperChunkerV3()

    v2_questions_gold: list[dict] = []
    v3_questions_gold: list[dict] = []
    v2_rankings: dict[str, dict[str, list[dict]]] = {"bm25": {}, "dense": {}, "hybrid_rrf": {}}
    v3_rankings: dict[str, dict[str, list[dict]]] = {"bm25": {}, "dense": {}, "hybrid_rrf": {}}
    v3_chunks_by_id: dict[str, dict] = {}
    v3_all_chunks: list[dict] = []
    v2_chunk_counts: dict[str, int] = {}
    v3_chunk_counts: dict[str, int] = {}
    mapping_audit_rows: list[dict] = []

    for jp in paper_paths:
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        ext_text = read_canonical_text(pdata["extracted_text_path"])
        ext_blocks = parse_extracted_blocks(ext_text)
        pdf_path = resolve_pdf_for_paper(pid, Path(pdf_dir))

        _, v2_chunks = build_paper_chunks_v2(pid, pdf_path)
        v2_chunk_counts[pid] = len(v2_chunks)

        v3_pages = v3_parser.parse(pdf_path, paper_id=pid)
        v3_chunks = v3_chunker.create_chunks_from_pages(pid, v3_pages)
        v3_chunk_counts[pid] = len(v3_chunks)
        v3_all_chunks.extend(v3_chunks)
        for c in v3_chunks:
            v3_chunks_by_id[c["chunk_id"]] = c

        # Map gold spans for V2 and V3
        for q in pdata["questions"]:
            qid = q["id"]
            if not q["answerable"]:
                base_q = {**q, "paper_id": pid, "mapped_spans": []}
                v2_questions_gold.append(base_q)
                v3_questions_gold.append(base_q)
                continue

            v2_spans = []
            v3_spans = []
            for role in ("gold_direct", "gold_supporting"):
                for sp in q[role]:
                    m2 = map_gold_span_to_v2_chunks(pid, sp, ext_blocks, v2_chunks)
                    m2["gold_role"] = role
                    v2_spans.append(m2)

                    m3 = map_gold_span_to_v3_chunks(pid, sp, ext_blocks, v3_chunks)
                    m3["gold_role"] = role
                    v3_spans.append(m3)

                    mapping_audit_rows.append({
                        "question_id": qid,
                        "paper_id": pid,
                        "question_type": q["type"],
                        "gold_role": role,
                        "page": m3["page"],
                        "evidence_type": m3["evidence_type"],
                        "mapping_method": m3["mapping_method"],
                        "n_matched_chunks": len(m3["matched_chunk_ids"]),
                        "matched_chunk_ids": "|".join(m3["matched_chunk_ids"]),
                        "requires_all_chunks": m3["requires_all_chunks"],
                        "ambiguous": m3["ambiguous"],
                        "quote_preview": m3["quote"][:120].replace("\n", " "),
                        "source_provenance": m3["source_provenance"],
                    })

            v2_questions_gold.append({**q, "paper_id": pid, "mapped_spans": v2_spans})
            v3_questions_gold.append({**q, "paper_id": pid, "mapped_spans": v3_spans})

        # Build isolated per-paper indices for V2 and V3
        v2_bm25 = BM25Retriever(v2_chunks)
        v2_dense = DenseRetriever(v2_chunks)
        v2_hybrid = HybridRRFRetriever(v2_chunks, k_rrf=60)

        v3_bm25 = BM25Retriever(v3_chunks)
        v3_dense = DenseRetriever(v3_chunks)
        v3_hybrid = HybridRRFRetriever(v3_chunks, k_rrf=60)

        for q in pdata["questions"]:
            qid = q["id"]
            qtxt = q["question"]
            v2_b_rank = v2_bm25.rank(qtxt)
            v2_d_rank = v2_dense.rank(qtxt)
            v2_rankings["bm25"][qid] = v2_b_rank
            v2_rankings["dense"][qid] = v2_d_rank
            v2_rankings["hybrid_rrf"][qid] = v2_hybrid.fuse(v2_d_rank, v2_b_rank)

            v3_b_rank = v3_bm25.rank(qtxt)
            v3_d_rank = v3_dense.rank(qtxt)
            v3_rankings["bm25"][qid] = v3_b_rank
            v3_rankings["dense"][qid] = v3_d_rank
            v3_rankings["hybrid_rrf"][qid] = v3_hybrid.fuse(v3_d_rank, v3_b_rank)

    # Audit check: fail loudly if any span is unmapped
    unmapped = [r for r in mapping_audit_rows if r["n_matched_chunks"] == 0]
    ambiguous = [r for r in mapping_audit_rows if r["ambiguous"]]
    by_ev_type: dict[str, int] = {}
    by_method: dict[str, int] = {}
    for r in mapping_audit_rows:
        by_ev_type[r["evidence_type"]] = by_ev_type.get(r["evidence_type"], 0) + 1
        by_method[r["mapping_method"]] = by_method.get(r["mapping_method"], 0) + 1

    mapping_audit = {
        "total_gold_spans": len(mapping_audit_rows),
        "successfully_mapped_spans": len(mapping_audit_rows) - len(unmapped),
        "unmapped_spans_count": len(unmapped),
        "ambiguous_spans_count": len(ambiguous),
        "counts_by_evidence_type": by_ev_type,
        "counts_by_mapping_method": by_method,
        "unmapped_spans": unmapped,
        "spans": mapping_audit_rows,
    }
    if unmapped:
        raise RuntimeError(f"V3 gold mapping failed: {len(unmapped)} unmapped spans: {unmapped}")

    # Evaluate V2, V3 Raw, and V3 Generation-Eligible across all 3 retrieval arms
    arms = ("bm25", "dense", "hybrid_rrf")
    v2_eval = {arm: evaluate_v2_arm(v2_questions_gold, v2_rankings[arm], cutoffs=CUTOFFS) for arm in arms}
    v3_raw_eval = {arm: evaluate_v2_arm(v3_questions_gold, v3_rankings[arm], cutoffs=CUTOFFS) for arm in arms}
    v3_elig_eval = {
        arm: _evaluate_eligible_at_cutoffs(v3_questions_gold, v3_rankings[arm], v3_chunks_by_id)
        for arm in arms
    }

    # Propagate V3 evidence_type onto V2 spans for fair type-level breakdown
    v3_etype_by_key = {
        (q["id"], sp["start"], sp["end"]): sp["evidence_type"]
        for q in v3_questions_gold if q["answerable"]
        for sp in q["mapped_spans"]
    }
    for q in v2_questions_gold:
        if q["answerable"]:
            for sp in q["mapped_spans"]:
                sp["evidence_type"] = v3_etype_by_key[(q["id"], sp["start"], sp["end"])]

    v2_by_type = {arm: _span_recall_by_evidence_type(v2_questions_gold, v2_rankings[arm], None, False) for arm in arms}
    v3_raw_by_type = {arm: _span_recall_by_evidence_type(v3_questions_gold, v3_rankings[arm], None, False) for arm in arms}
    v3_elig_by_type = {arm: _span_recall_by_evidence_type(v3_questions_gold, v3_rankings[arm], v3_chunks_by_id, True) for arm in arms}

    # Per-question comparison rows & withheld diagnostics
    ans_v2_by_id = {q["id"]: q for q in v2_questions_gold if q["answerable"]}
    ans_v3_by_id = {q["id"]: q for q in v3_questions_gold if q["answerable"]}
    per_question_rows: list[dict] = []
    withheld_summary_by_arm: dict[str, dict] = {}

    for arm in arms:
        raw_hits_no_elig = {str(k): 0 for k in EVAL_CUTOFFS}
        total_withheld = {str(k): 0 for k in EVAL_CUTOFFS}
        for q in v3_questions_gold:
            qid = q["id"]
            if not q["answerable"]:
                continue
            q2 = ans_v2_by_id[qid]
            q3 = ans_v3_by_id[qid]
            row = {
                "question_id": qid,
                "paper_id": q["paper_id"],
                "question_type": q["type"],
                "arm": arm,
            }
            for k in EVAL_CUTOFFS:
                h2 = int(_question_all_gold_hit_at_k(q2, v2_rankings[arm][qid], k))
                h3_raw = int(_question_all_gold_hit_at_k(q3, v3_rankings[arm][qid], k))
                h3_elig = int(_question_eligible_gold_hit_at_k(q3, v3_rankings[arm][qid], v3_chunks_by_id, k))
                w_cnt = sum(
                    1 for it in v3_rankings[arm][qid][:k]
                    if not _check_review_eligibility(
                        v3_chunks_by_id[it["chunk_id"]].get("requires_visual_review"),
                        v3_chunks_by_id[it["chunk_id"]].get("evidence_review_status"),
                    )[0]
                )
                total_withheld[str(k)] += w_cnt
                if h3_raw == 1 and h3_elig == 0:
                    raw_hits_no_elig[str(k)] += 1
                row[f"v2_hit_at_{k}"] = h2
                row[f"v3_raw_hit_at_{k}"] = h3_raw
                row[f"v3_eligible_hit_at_{k}"] = h3_elig
                row[f"v3_withheld_in_top_{k}"] = w_cnt
            per_question_rows.append(row)
        withheld_summary_by_arm[arm] = {
            "total_withheld_passages_across_50_ans": total_withheld,
            "questions_raw_gold_retrieved_but_no_eligible_gold": raw_hits_no_elig,
        }

    # Paired bootstrap comparisons (1000 resamples, seed=42)
    bootstrap_results: dict[str, dict] = {}
    ans_qids = [q["id"] for q in v3_questions_gold if q["answerable"]]
    for arm in arms:
        bootstrap_results[arm] = {}
        for k in EVAL_CUTOFFS:
            h2_vec = [_question_all_gold_hit_at_k(ans_v2_by_id[qid], v2_rankings[arm][qid], k) for qid in ans_qids]
            h3_raw_vec = [_question_all_gold_hit_at_k(ans_v3_by_id[qid], v3_rankings[arm][qid], k) for qid in ans_qids]
            h3_elig_vec = [_question_eligible_gold_hit_at_k(ans_v3_by_id[qid], v3_rankings[arm][qid], v3_chunks_by_id, k) for qid in ans_qids]

            b_raw = paired_bootstrap_recall_diff(h3_raw_vec, h2_vec, n_resamples=n_resamples, seed=seed)
            b_elig = paired_bootstrap_recall_diff(h3_elig_vec, h2_vec, n_resamples=n_resamples, seed=seed)
            bootstrap_results[arm][f"at_{k}"] = {
                "v3_raw_vs_v2": {
                    "v2_recall": b_raw["dense_at_5_recall"],
                    "v3_raw_recall": b_raw["hybrid_rrf_at_8_recall"],
                    "mean_paired_diff": b_raw["recall_diff"],
                    "ci_lower": b_raw["ci_lower"],
                    "ci_upper": b_raw["ci_upper"],
                    "n_paired_questions": b_raw["n_paired_questions"],
                    "n_resamples": b_raw["n_resamples"],
                    "seed": b_raw["seed"],
                },
                "v3_eligible_vs_v2": {
                    "v2_recall": b_elig["dense_at_5_recall"],
                    "v3_eligible_recall": b_elig["hybrid_rrf_at_8_recall"],
                    "mean_paired_diff": b_elig["recall_diff"],
                    "ci_lower": b_elig["ci_lower"],
                    "ci_upper": b_elig["ci_upper"],
                    "n_paired_questions": b_elig["n_paired_questions"],
                    "n_resamples": b_elig["n_resamples"],
                    "seed": b_elig["seed"],
                },
            }

    v3_flag_cov = measure_v3_review_flag_coverage(v3_all_chunks)
    retrieval_metrics = {
        "experiment_type": "exploratory_paper_scoped_v3_vs_v2",
        "note": "Exploratory retrieval benchmark only; NOT an official preregistered Gate 1 pass. Unanswerable questions (n=10) are excluded from gold-recall denominators.",
        "n_total_questions": 60,
        "n_answerable": 50,
        "n_unanswerable": 10,
        "chunk_counts": {"v2": v2_chunk_counts, "v3": v3_chunk_counts},
        "v3_chunk_review_coverage": v3_flag_cov,
        "v2_metrics": {arm: _extract_cutoff_table(v2_eval[arm]) for arm in arms},
        "v3_raw_retrieval_metrics": {arm: _extract_cutoff_table(v3_raw_eval[arm]) for arm in arms},
        "v3_generation_eligible_metrics": {arm: v3_elig_eval[arm]["by_cutoff"] for arm in arms},
        "span_recall_by_evidence_type": {
            "v2": v2_by_type,
            "v3_raw": v3_raw_by_type,
            "v3_eligible": v3_elig_by_type,
        },
        "withheld_diagnostics_answerable": withheld_summary_by_arm,
    }

    metadata = {
        "experiment_type": "exploratory_paper_scoped_v3_vs_v2",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "chunking_config": get_chunking_config(),
        "retrieval_config": {
            "bm25": {"k1": 1.5, "b": 0.75},
            "dense": {"model": "BAAI/bge-small-en-v1.5", "normalize_embeddings": True},
            "hybrid_rrf": {"k_rrf": 60},
            "paper_scoped": True,
            "cutoffs_evaluated": list(EVAL_CUTOFFS),
        },
        "bootstrap_config": {"n_resamples": n_resamples, "seed": seed},
    }

    # Render Markdown comparison report
    md_lines = [
        "# Exploratory Paper-Scoped V3 vs V2 Retrieval Benchmark",
        "",
        "> **Exploratory Notice:** This is an exploratory paper-scoped comparison because V3 changes the PDF parser and chunk boundaries. It is **not** an official preregistered Gate 1 run. Unanswerable questions (`n=10`) are excluded from gold-recall denominators.",
        "",
        f"- **Git Commit:** `{metadata['git_commit']}`",
        f"- **Questions:** `60` (`50` answerable, `10` unanswerable) | **Gold spans mapped (V3):** `{mapping_audit['successfully_mapped_spans']}/{mapping_audit['total_gold_spans']}`",
        f"- **V2 total chunks:** `{sum(v2_chunk_counts.values())}` | **V3 total chunks:** `{sum(v3_chunk_counts.values())}` (`{v3_flag_cov['verified_chunks']}` verified, `{v3_flag_cov['flagged_chunks']}` requires_visual_review)",
        "",
        "## 1. Raw Retrieval Coverage vs. Generation-Eligible Evidence Coverage",
        "",
        "| Arm | Cutoff | V2 All-Gold | V3 Raw All-Gold | V3 Eligible All-Gold | V2 MRR | V3 Raw MRR | V3 Eligible MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        for k in EVAL_CUTOFFS:
            sk = str(k)
            m2 = retrieval_metrics["v2_metrics"][arm][sk]
            m3r = retrieval_metrics["v3_raw_retrieval_metrics"][arm][sk]
            m3e = retrieval_metrics["v3_generation_eligible_metrics"][arm][sk]
            md_lines.append(
                f"| `{arm}` | @{k} | {m2['all_gold_recall']:.4f} | {m3r['all_gold_recall']:.4f} | "
                f"{m3e['all_gold_recall']:.4f} | {m2['mrr']:.4f} | {m3r['mrr']:.4f} | {m3e['mrr']:.4f} |"
            )

    md_lines.extend([
        "",
        "## 2. Paired Bootstrap Differences (1,000 resamples, seed=42)",
        "",
        "| Arm | Cutoff | V3 Raw - V2 (95% CI) | V3 Eligible - V2 (95% CI) |",
        "|---|---:|---|---|",
    ])
    for arm in arms:
        for k in EVAL_CUTOFFS:
            br = bootstrap_results[arm][f"at_{k}"]["v3_raw_vs_v2"]
            be = bootstrap_results[arm][f"at_{k}"]["v3_eligible_vs_v2"]
            md_lines.append(
                f"| `{arm}` | @{k} | {br['mean_paired_diff']:+.4f} [{br['ci_lower']:+.4f}, {br['ci_upper']:+.4f}] | "
                f"{be['mean_paired_diff']:+.4f} [{be['ci_lower']:+.4f}, {be['ci_upper']:+.4f}] |"
            )

    md_lines.extend([
        "",
        "## 3. Span Recall @8 by Evidence Type",
        "",
        "| Arm | Evidence Type | Spans | V2 Recall@8 | V3 Raw Recall@8 | V3 Eligible Recall@8 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for arm in arms:
        for etype, rec in sorted(v3_raw_by_type[arm].items()):
            r2 = v2_by_type[arm].get(etype, {}).get("recall_at_8", 0.0)
            re_ = v3_elig_by_type[arm].get(etype, {}).get("recall_at_8", 0.0)
            md_lines.append(
                f"| `{arm}` | `{etype}` | {rec['n_spans']} | {r2:.4f} | {rec['recall_at_8']:.4f} | {re_:.4f} |"
            )

    md_lines.extend([
        "",
        "## 4. Mapping Audit & Withheld Evidence Summary",
        "",
        f"- **Mapping methods:** `{by_method}`",
        f"- **Ambiguous mappings:** `{len(ambiguous)}`",
        f"- **Withheld diagnostics (answerable):** `{withheld_summary_by_arm}`",
        "",
    ])

    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "v3_gold_mapping_audit.json").write_text(
        json.dumps(mapping_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    csv_map_fields = [k for k in mapping_audit_rows[0].keys() if k != "source_provenance"]
    with (out_path / "v3_gold_mapping_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_map_fields)
        w.writeheader()
        for r in mapping_audit_rows:
            w.writerow({k: r[k] for k in csv_map_fields})

    with (out_path / "v2_v3_per_question_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_question_rows[0].keys()))
        w.writeheader()
        w.writerows(per_question_rows)

    (out_path / "retrieval_metrics.json").write_text(
        json.dumps(retrieval_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "paired_bootstrap_results.json").write_text(
        json.dumps(bootstrap_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "retrieval_comparison_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_path / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "out_dir": str(out_path),
        "mapping_audit": {k: v for k, v in mapping_audit.items() if k != "spans"},
        "retrieval_metrics": retrieval_metrics,
        "bootstrap_results": bootstrap_results,
    }


if __name__ == "__main__":
    res = run_v3_vs_v2_benchmark()
    print("OUT_DIR:", res["out_dir"])
    print("MAPPING:", res["mapping_audit"])
    print("V2 HYBRID:", res["retrieval_metrics"]["v2_metrics"]["hybrid_rrf"])
    print("V3 RAW HYBRID:", res["retrieval_metrics"]["v3_raw_retrieval_metrics"]["hybrid_rrf"])
    print("V3 ELIG HYBRID:", res["retrieval_metrics"]["v3_generation_eligible_metrics"]["hybrid_rrf"])
