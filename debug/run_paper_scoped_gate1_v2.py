"""
Exploratory Paper-Scoped V2 Retrieval Evaluation (debug/run_paper_scoped_gate1_v2.py).

Evaluates SectionParserV2 + PaperChunkerV2 on the 5-paper, 60-question benchmark
using per-paper isolated Dense, BM25, and Hybrid RRF indices, remaps gold spans
to V2 chunks, and compares V2 against the V1 exploratory paper-scoped baseline.

This is an exploratory diagnostic, NOT the preregistered official Gate 1 benchmark.
"""
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ingestion.chunker_v2 import PaperChunkerV2
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser_v2 import SectionParserV2
from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.corpus import get_chunking_config
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import evaluate_gate1_arm, parse_extracted_blocks
from benchmark.retrieval.statistics import paired_bootstrap_recall_diff
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files

CUTOFFS = (1, 3, 5, 8, 10)
DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
DEFAULT_OUT_DIR = Path("benchmark/outputs/exploratory_paper_scoped_v2")
DEFAULT_V1_RESULTS = Path("benchmark/outputs/exploratory_paper_scoped/gate1_results.json")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_paper_chunks_v2(
    paper_id: str,
    pdf_path: str | Path,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Extract and chunk a single PDF using PDFParser -> SectionParserV2 -> PaperChunkerV2."""
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF not found for {paper_id}: {pdf_path}")

    pages = PDFParser().parse(str(pdf_file))
    sections = SectionParserV2().organize(pages)
    kwargs = {}
    if chunk_size is not None:
        kwargs["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        kwargs["chunk_overlap"] = chunk_overlap
    chunks = PaperChunkerV2(**kwargs).create_chunks(paper_id, sections)
    return sections, chunks


def _find_norm_ws_spans_in_raw(raw_text: str, norm_quote: str) -> list[tuple[int, int]]:
    """
    Find all occurrences of `norm_quote` in `_norm_ws(raw_text)` and return each
    occurrence's exact (start, end) character offsets in `raw_text`.
    """
    if not norm_quote or not raw_text:
        return []

    norm_chars: list[str] = []
    orig_indices: list[int] = []
    in_ws = True  # strips leading whitespace like _norm_ws()
    for idx, ch in enumerate(raw_text):
        if ch.isspace():
            if not in_ws:
                norm_chars.append(" ")
                orig_indices.append(idx)
                in_ws = True
        else:
            norm_chars.append(ch)
            orig_indices.append(idx)
            in_ws = False
    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        orig_indices.pop()

    norm_str = "".join(norm_chars)
    spans: list[tuple[int, int]] = []
    pos = 0
    qlen = len(norm_quote)
    while True:
        hit = norm_str.find(norm_quote, pos)
        if hit == -1:
            break
        raw_start = orig_indices[hit]
        raw_end = orig_indices[hit + qlen - 1] + 1
        spans.append((raw_start, raw_end))
        pos = hit + 1
    return spans


def map_gold_span_to_v2_chunks(
    paper_id: str,
    span: dict,
    extracted_blocks: list[dict],
    v2_chunks: list[dict],
) -> dict:
    """
    Map a global [start, end) gold span to ALL matching V2 chunks on the same page.

    - Uses exact source occurrence coordinates (`char_start + rel_start`, `char_start + rel_end`)
      within each V2 (section, subsection) so overlapping windows containing the SAME occurrence
      are kept as alternative candidates, while distinct occurrences at different positions are
      never silently conflated.
    - When multiple distinct occurrences exist on the page, attempts 1-to-1 disambiguation using
      the gold span's global offset in `extracted_blocks`; if disambiguation is not reliable,
      flags the span as `ambiguous` so validation fails loudly.
    - Spans straddling adjacent chunks (`boundary_overlap`) set `requires_all_chunks=True`.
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
            "match_type": "unmapped_block",
        }

    page = target_block["page"]
    page_chunks = sorted(
        (c for c in v2_chunks if c["paper_id"] == paper_id and c["page"] == page),
        key=lambda c: int(c["chunk_id"].rsplit("_", 1)[-1]),
    )
    norm_quote = _norm_ws(quote)

    # Collect (occurrence_key, chunk_id) pairs using V2 section-relative offsets
    occ_to_cids: dict[tuple, list[str]] = {}
    for c in page_chunks:
        ev = c["evidence_text"]
        c_start = c.get("char_start", 0)
        rel_spans = _find_norm_ws_spans_in_raw(ev, norm_quote)
        for rel_s, rel_e in rel_spans:
            occ_key = (c.get("section"), c.get("subsection"), c_start + rel_s, c_start + rel_e)
            occ_to_cids.setdefault(occ_key, [])
            if c["chunk_id"] not in occ_to_cids[occ_key]:
                occ_to_cids[occ_key].append(c["chunk_id"])

    if occ_to_cids:
        if len(occ_to_cids) == 1:
            only_cids = next(iter(occ_to_cids.values()))
            return {
                "quote": quote,
                "start": start,
                "end": end,
                "section": target_block["section"],
                "page": page,
                "matched_chunk_ids": only_cids,
                "requires_all_chunks": False,
                "ambiguous": False,
                "match_type": "exact_normalized",
            }

        # Multiple distinct occurrences exist on this page: attempt strict 1-to-1
        # source-offset disambiguation across all extracted blocks on the same page.
        page_ext_blocks = [b for b in extracted_blocks if b["page"] == page]
        ext_global_occs: list[int] = []
        for blk in page_ext_blocks:
            for rel_s, _ in _find_norm_ws_spans_in_raw(blk["body_text"], norm_quote):
                ext_global_occs.append(blk["body_start"] + rel_s)

        ordered_v2_occs = sorted(
            occ_to_cids.items(),
            key=lambda kv: (min(int(cid.rsplit("_", 1)[-1]) for cid in kv[1]), kv[0][2]),
        )
        if len(ext_global_occs) == len(ordered_v2_occs) and len(ext_global_occs) > 1:
            # Find which occurrence in extracted text corresponds to `start`
            rel_target = start - target_block["body_start"]
            block_occs = _find_norm_ws_spans_in_raw(target_block["body_text"], norm_quote)
            matched_global_pos = None
            for rs, re_ in block_occs:
                if rs <= rel_target <= re_:
                    matched_global_pos = target_block["body_start"] + rs
                    break
            if matched_global_pos is not None and matched_global_pos in ext_global_occs:
                occ_idx = ext_global_occs.index(matched_global_pos)
                chosen_cids = ordered_v2_occs[occ_idx][1]
                return {
                    "quote": quote,
                    "start": start,
                    "end": end,
                    "section": target_block["section"],
                    "page": page,
                    "matched_chunk_ids": chosen_cids,
                    "requires_all_chunks": False,
                    "ambiguous": False,
                    "match_type": "exact_normalized",
                }

        all_cids: list[str] = []
        for cids in occ_to_cids.values():
            for cid in cids:
                if cid not in all_cids:
                    all_cids.append(cid)
        return {
            "quote": quote,
            "start": start,
            "end": end,
            "section": target_block["section"],
            "page": page,
            "matched_chunk_ids": all_cids,
            "requires_all_chunks": False,
            "ambiguous": True,
            "match_type": "ambiguous",
        }

    # If the gold span starts with a heading that V2 promoted to metadata (heading + chunk_0),
    # match against _norm_ws(f"{c['heading']} {c['evidence_text']}") for chunk_index == 0.
    heading_chunk_objs = [
        c
        for c in page_chunks
        if c.get("chunk_index", 0) == 0
        and c.get("heading")
        and norm_quote
        and norm_quote in _norm_ws(f"{c['heading']} {c['evidence_text']}")
    ]
    if heading_chunk_objs:
        is_ambiguous = len(heading_chunk_objs) > 1
        return {
            "quote": quote,
            "start": start,
            "end": end,
            "section": target_block["section"],
            "page": page,
            "matched_chunk_ids": [c["chunk_id"] for c in heading_chunk_objs],
            "requires_all_chunks": False,
            "ambiguous": is_ambiguous,
            "match_type": "ambiguous" if is_ambiguous else "heading_plus_evidence",
        }

    # Boundary-overlap fallback across contiguous V2 chunks on the same page
    def _join_window_text(window: list[dict]) -> str:
        parts = [window[0]["evidence_text"]]
        for prev, curr in zip(window, window[1:]):
            if (
                (prev.get("section"), prev.get("subsection"))
                == (curr.get("section"), curr.get("subsection"))
                and curr["char_start"] < prev["char_end"]
            ):
                skip = prev["char_end"] - curr["char_start"]
                parts.append(curr["evidence_text"][skip:])
            else:
                parts.append(curr["evidence_text"])
        return _norm_ws(" ".join(parts))

    for win in (2, 3):
        if len(page_chunks) < win:
            continue
        for i in range(len(page_chunks) - win + 1):
            window = page_chunks[i : i + win]
            combined = _join_window_text(window)
            if norm_quote and norm_quote in combined:
                # Ensure minimal window (neither prefix nor suffix alone contains the quote)
                left_only = _join_window_text(window[:-1])
                right_only = _join_window_text(window[1:])
                if norm_quote not in left_only and norm_quote not in right_only:
                    cids = [c["chunk_id"] for c in window]
                    return {
                        "quote": quote,
                        "start": start,
                        "end": end,
                        "section": target_block["section"],
                        "page": page,
                        "matched_chunk_ids": cids,
                        "requires_all_chunks": True,
                        "required_chunk_ids": cids,
                        "ambiguous": False,
                        "match_type": "boundary_overlap",
                    }

    return {
        "quote": quote,
        "start": start,
        "end": end,
        "section": target_block["section"],
        "page": page,
        "matched_chunk_ids": [],
        "requires_all_chunks": False,
        "ambiguous": False,
        "match_type": "unmapped",
    }


def evaluate_v2_arm(
    questions_with_gold: list[dict],
    rankings_by_qid: dict[str, list[dict]],
    cutoffs: tuple[int, ...] = CUTOFFS,
) -> dict:
    """
    Evaluate one retrieval arm while enforcing `requires_all_chunks` for any
    multi-chunk `boundary_overlap` span (expanding it into required component units
    before delegating to `evaluate_gate1_arm`).
    """
    expanded_questions = []
    for q in questions_with_gold:
        if not q["answerable"]:
            expanded_questions.append(q)
            continue
        exp_spans = []
        for sp in q["mapped_spans"]:
            if sp.get("requires_all_chunks"):
                for cid in sp["matched_chunk_ids"]:
                    exp_spans.append({**sp, "matched_chunk_ids": [cid]})
            else:
                exp_spans.append(sp)
        expanded_questions.append({**q, "mapped_spans": exp_spans})
    return evaluate_gate1_arm(expanded_questions, rankings_by_qid, cutoffs=cutoffs)


def validate_v2_mappings(questions_with_gold: list[dict]) -> dict:
    """Validate 100% non-ambiguous gold-span mapping coverage and return diagnostics."""
    n_total = len(questions_with_gold)
    n_ans = sum(1 for q in questions_with_gold if q["answerable"])
    n_unans = n_total - n_ans

    n_spans = 0
    n_mapped = 0
    unmapped_details = []
    ambiguous_details = []
    match_types: dict[str, int] = {}
    chunks_per_span: list[int] = []

    for q in questions_with_gold:
        if not q["answerable"]:
            continue
        for sp in q["mapped_spans"]:
            n_spans += 1
            mtype = sp["match_type"]
            match_types[mtype] = match_types.get(mtype, 0) + 1
            cids = sp["matched_chunk_ids"]
            chunks_per_span.append(len(cids))
            if sp.get("ambiguous") or mtype == "ambiguous":
                ambiguous_details.append({
                    "question_id": q["id"],
                    "paper_id": q["paper_id"],
                    "page": sp["page"],
                    "matched_chunk_ids": cids,
                    "quote": sp["quote"],
                })
            elif cids:
                n_mapped += 1
            else:
                unmapped_details.append({
                    "question_id": q["id"],
                    "paper_id": q["paper_id"],
                    "page": sp["page"],
                    "match_type": mtype,
                    "quote": sp["quote"],
                })

    summary = {
        "n_questions": n_total,
        "n_answerable": n_ans,
        "n_unanswerable": n_unans,
        "n_gold_spans": n_spans,
        "n_mapped_spans": n_mapped,
        "n_unmapped_spans": len(unmapped_details),
        "n_ambiguous_spans": len(ambiguous_details),
        "match_type_counts": match_types,
        "min_chunks_per_span": min(chunks_per_span) if chunks_per_span else 0,
        "max_chunks_per_span": max(chunks_per_span) if chunks_per_span else 0,
        "mean_chunks_per_span": round(statistics.mean(chunks_per_span), 4) if chunks_per_span else 0.0,
        "unmapped_details": unmapped_details,
        "ambiguous_details": ambiguous_details,
    }
    if unmapped_details or ambiguous_details:
        raise RuntimeError(
            f"V2 gold mapping failed: {len(unmapped_details)} unmapped, "
            f"{len(ambiguous_details)} ambiguous out of {n_spans} span(s)."
        )
    return summary


def _compute_group_metrics(eval_results: dict, questions_with_gold: list[dict], group_key: str) -> dict:
    """Compute All-Gold Recall@5/@8/@10 and MRR grouped by paper_id or type."""
    groups = sorted({q[group_key] for q in questions_with_gold if q["answerable"]})
    out = {}
    for g in groups:
        qids = [q["id"] for q in questions_with_gold if q["answerable"] and q[group_key] == g]
        n = len(qids)
        out[g] = {"n_answerable": n, "arms": {}}
        for arm in ("dense", "bm25", "hybrid_rrf"):
            pq = eval_results[arm]["per_question"]
            rows = [pq[qid] for qid in qids]
            out[g]["arms"][arm] = {
                "all_gold_recall_at_5": round(sum(r["cutoffs"]["@5"]["all_gold_hit"] for r in rows) / n, 4),
                "all_gold_recall_at_8": round(sum(r["cutoffs"]["@8"]["all_gold_hit"] for r in rows) / n, 4),
                "all_gold_recall_at_10": round(sum(r["cutoffs"]["@10"]["all_gold_hit"] for r in rows) / n, 4),
                "all_gold_mrr": round(
                    sum((1.0 / r["all_gold_rank"]) if r["all_gold_rank"] else 0.0 for r in rows) / n, 4
                ),
            }
    return out


def _load_v1_paper_questions(v1_payload: dict) -> dict[str, dict]:
    """Fail-closed loader for V1 source question definitions from run_metadata.paper_json_paths."""
    pj_paths = v1_payload.get("run_metadata", {}).get("paper_json_paths")
    if not isinstance(pj_paths, list) or not pj_paths:
        raise ValueError("V1 payload missing non-empty run_metadata.paper_json_paths for source identity verification.")

    by_qid: dict[str, dict] = {}
    for pj in pj_paths:
        p = Path(pj)
        if not p.is_file():
            raise FileNotFoundError(f"Missing V1 source paper JSON: {pj}")
        pdata = json.loads(p.read_text(encoding="utf-8"))
        pid = pdata.get("paper_id")
        for q in pdata.get("questions", []):
            qid = q["id"]
            if qid in by_qid:
                raise ValueError(f"Duplicate question ID '{qid}' across V1 source paper JSONs.")
            by_qid[qid] = {**q, "paper_id": pid}
    return by_qid


def verify_v1_v2_identity(
    v1_payload: dict,
    questions_with_gold: list[dict],
    v1_paper_questions: dict[str, dict] | None = None,
) -> None:
    """
    Fail-closed verification of identical question IDs, question text, paper IDs,
    types, answerability, and exact gold span (gold_role, quote, start, end) multisets.
    """
    v1_map = {m["id"]: m for m in v1_payload["gold_chunk_mappings"]}
    v2_map = {q["id"]: q for q in questions_with_gold}
    if set(v1_map) != set(v2_map):
        raise ValueError(f"Question ID mismatch between V1 and V2: {set(v1_map) ^ set(v2_map)}")

    v1_pq = v1_payload["evaluation"]["dense"]["per_question"]
    v1_src = v1_paper_questions if v1_paper_questions is not None else _load_v1_paper_questions(v1_payload)
    if set(v1_src) != set(v1_map):
        raise ValueError(
            f"Incomplete V1 source question coverage: missing={sorted(set(v1_map) - set(v1_src))}, "
            f"extra={sorted(set(v1_src) - set(v1_map))}"
        )

    for qid, q2 in v2_map.items():
        m1 = v1_map[qid]
        r1 = v1_pq[qid]
        q1_src = v1_src[qid]
        if m1["paper_id"] != q2["paper_id"]:
            raise ValueError(f"{qid}: paper_id mismatch ({m1['paper_id']} != {q2['paper_id']})")
        if bool(m1["answerable"]) != bool(q2["answerable"]):
            raise ValueError(f"{qid}: answerable mismatch")
        if r1["type"] != q2["type"]:
            raise ValueError(f"{qid}: type mismatch ({r1['type']} != {q2['type']})")
        if q1_src.get("question") != q2.get("question"):
            raise ValueError(f"{qid}: question text mismatch")
        if q1_src.get("paper_id") != q2["paper_id"]:
            raise ValueError(f"{qid}: source paper_id mismatch")

        v1_spans = m1["mapped_spans"]
        v2_spans = q2["mapped_spans"]
        if len(v1_spans) != len(v2_spans):
            raise ValueError(f"{qid}: total span count mismatch ({len(v1_spans)} != {len(v2_spans)})")

        def _span_counter(spans: list[dict]) -> Counter:
            return Counter(
                (sp.get("gold_role"), sp.get("quote"), sp.get("start"), sp.get("end"))
                for sp in spans
            )

        c1 = _span_counter(v1_spans)
        c2 = _span_counter(v2_spans)
        if c1 != c2:
            raise ValueError(f"{qid}: gold span multiset mismatch (V1={dict(c1)} vs V2={dict(c2)})")

        for role in ("gold_direct", "gold_supporting"):
            n1 = sum(1 for sp in v1_spans if sp.get("gold_role") == role)
            n2 = sum(1 for sp in v2_spans if sp.get("gold_role") == role)
            if n1 != n2:
                raise ValueError(f"{qid}: {role} count mismatch ({n1} != {n2})")


def compare_v1_and_v2(v1_payload: dict, v2_payload: dict, questions_with_gold: list[dict]) -> dict:
    """Build side-by-side V1 vs V2 comparison with exploratory paired bootstrap."""
    verify_v1_v2_identity(v1_payload, questions_with_gold)

    summary_rows = []
    specs = [
        ("dense", "all_gold_recall", "@5", "Dense All-Gold Recall @5"),
        ("dense", "all_gold_recall", "@8", "Dense All-Gold Recall @8"),
        ("bm25", "all_gold_recall", "@8", "BM25 All-Gold Recall @8"),
        ("hybrid_rrf", "all_gold_recall", "@8", "Hybrid RRF All-Gold Recall @8"),
        ("dense", "all_gold_mrr", None, "Dense All-Gold MRR"),
        ("bm25", "all_gold_mrr", None, "BM25 All-Gold MRR"),
        ("hybrid_rrf", "all_gold_mrr", None, "Hybrid RRF All-Gold MRR"),
    ]
    for arm, metric, cutoff, label in specs:
        v1_ag = v1_payload["evaluation"][arm]["aggregate"]
        v2_ag = v2_payload["evaluation"][arm]["aggregate"]
        v1_val = v1_ag[metric][cutoff] if cutoff else v1_ag[metric]
        v2_val = v2_ag[metric][cutoff] if cutoff else v2_ag[metric]
        summary_rows.append({
            "label": label,
            "arm": arm,
            "metric": metric,
            "cutoff": cutoff,
            "v1": v1_val,
            "v2": v2_val,
            "diff": round(v2_val - v1_val, 4),
        })

    ans_qids = sorted(q["id"] for q in questions_with_gold if q["answerable"])
    q_meta = {q["id"]: q for q in questions_with_gold}

    question_deltas = {}
    bootstrap_exploratory = {}
    for arm in ("dense", "bm25", "hybrid_rrf"):
        v1_pq = v1_payload["evaluation"][arm]["per_question"]
        v2_pq = v2_payload["evaluation"][arm]["per_question"]
        fixed_at_8 = []
        regressed_at_8 = []
        v1_hits_8, v2_hits_8 = [], []
        v1_hits_5, v2_hits_5 = [], []

        for qid in ans_qids:
            h1_8 = float(v1_pq[qid]["cutoffs"]["@8"]["all_gold_hit"])
            h2_8 = float(v2_pq[qid]["cutoffs"]["@8"]["all_gold_hit"])
            h1_5 = float(v1_pq[qid]["cutoffs"]["@5"]["all_gold_hit"])
            h2_5 = float(v2_pq[qid]["cutoffs"]["@5"]["all_gold_hit"])
            v1_hits_8.append(h1_8)
            v2_hits_8.append(h2_8)
            v1_hits_5.append(h1_5)
            v2_hits_5.append(h2_5)

            if h1_8 == 0.0 and h2_8 == 1.0:
                fixed_at_8.append({
                    "id": qid,
                    "paper_id": q_meta[qid]["paper_id"],
                    "type": q_meta[qid]["type"],
                    "v1_all_gold_rank": v1_pq[qid]["all_gold_rank"],
                    "v2_all_gold_rank": v2_pq[qid]["all_gold_rank"],
                })
            elif h1_8 == 1.0 and h2_8 == 0.0:
                regressed_at_8.append({
                    "id": qid,
                    "paper_id": q_meta[qid]["paper_id"],
                    "type": q_meta[qid]["type"],
                    "v1_all_gold_rank": v1_pq[qid]["all_gold_rank"],
                    "v2_all_gold_rank": v2_pq[qid]["all_gold_rank"],
                })

        question_deltas[arm] = {
            "fixed_at_8": fixed_at_8,
            "regressed_at_8": regressed_at_8,
        }
        raw_bs_8 = paired_bootstrap_recall_diff(
            v2_hits_8, v1_hits_8, n_resamples=1000, seed=42
        )
        bootstrap_exploratory[f"{arm}_at_8_v2_minus_v1"] = {
            "v1_recall": raw_bs_8["dense_at_5_recall"],
            "v2_recall": raw_bs_8["hybrid_rrf_at_8_recall"],
            "difference": raw_bs_8["recall_diff"],
            "ci_lower": raw_bs_8["ci_lower"],
            "ci_upper": raw_bs_8["ci_upper"],
            "n_paired_questions": raw_bs_8["n_paired_questions"],
            "n_resamples": raw_bs_8["n_resamples"],
            "seed": raw_bs_8["seed"],
            "ci_method": raw_bs_8["ci_method"],
        }
        if arm == "dense":
            raw_bs_5 = paired_bootstrap_recall_diff(
                v2_hits_5, v1_hits_5, n_resamples=1000, seed=42
            )
            bootstrap_exploratory["dense_at_5_v2_minus_v1"] = {
                "v1_recall": raw_bs_5["dense_at_5_recall"],
                "v2_recall": raw_bs_5["hybrid_rrf_at_8_recall"],
                "difference": raw_bs_5["recall_diff"],
                "ci_lower": raw_bs_5["ci_lower"],
                "ci_upper": raw_bs_5["ci_upper"],
                "n_paired_questions": raw_bs_5["n_paired_questions"],
                "n_resamples": raw_bs_5["n_resamples"],
                "seed": raw_bs_5["seed"],
                "ci_method": raw_bs_5["ci_method"],
            }

    return {
        "note": (
            "EXPLORATORY V1 vs V2 COMPARISON ONLY. Non-confirmatory; uses the same 5 papers "
            "and 60 questions inspected during error analysis. Official global Gate 1 remains FAIL."
        ),
        "summary_table": summary_rows,
        "question_deltas_at_8": question_deltas,
        "exploratory_paired_bootstrap": bootstrap_exploratory,
        "v1_by_paper": _compute_group_metrics(v1_payload["evaluation"], questions_with_gold, "paper_id"),
        "v2_by_paper": v2_payload["by_paper"],
        "v1_by_type": _compute_group_metrics(v1_payload["evaluation"], questions_with_gold, "type"),
        "v2_by_type": v2_payload["by_type"],
    }


def run_paper_scoped_v2_experiment(
    paper_json_paths: list[str] | None = None,
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    v1_results_path: str | Path = DEFAULT_V1_RESULTS,
    dense_model=None,
) -> dict:
    """Run isolated per-paper V2 retrieval evaluation and V1 vs V2 comparison."""
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {out_path}"
        )

    paths = paper_json_paths or sorted(glob.glob("benchmark/papers/*.json"))
    if len(paths) != 5:
        raise RuntimeError(f"Expected 5 paper JSON files in benchmark/papers/, found {len(paths)}: {paths}")

    errors, val_summary = validate_files(paths, pilot=False)
    if errors:
        raise ValueError(f"Annotation validation failed with {len(errors)} error(s): {errors}")

    pdf_dir_path = Path(pdf_dir)
    paper_pdf_map: dict[str, Path] = {}
    chunk_counts_by_paper: dict[str, int] = {}
    questions_with_gold: list[dict] = []
    rankings: dict[str, dict[str, list[dict]]] = {"dense": {}, "bm25": {}, "hybrid_rrf": {}}

    shared_dense_model = dense_model
    dense_model_info = None

    for jp in sorted(paths):
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        pdf_path = resolve_pdf_for_paper(pid, pdf_dir_path)
        paper_pdf_map[pid] = pdf_path

        ext_text = read_canonical_text(pdata["extracted_text_path"])
        extracted_blocks = parse_extracted_blocks(ext_text)
        _, paper_chunks = build_paper_chunks_v2(pid, pdf_path)
        chunk_counts_by_paper[pid] = len(paper_chunks)

        # Map gold spans to V2 chunks BEFORE any retrieval
        paper_questions = []
        for q in pdata["questions"]:
            mapped_spans = []
            if q["answerable"]:
                for field in ("gold_direct", "gold_supporting"):
                    for sp in q[field]:
                        m = map_gold_span_to_v2_chunks(pid, sp, extracted_blocks, paper_chunks)
                        m["gold_role"] = field
                        mapped_spans.append(m)
            q_entry = {
                "id": q["id"],
                "paper_id": pid,
                "question": q["question"],
                "type": q["type"],
                "answerable": q["answerable"],
                "mapped_spans": mapped_spans,
            }
            questions_with_gold.append(q_entry)
            paper_questions.append(q_entry)

        # Build isolated per-paper V2 retrieval indices using chunk['text']
        # (contextualized with V2 section/subsection header + retrieval-cleaned text)
        dense_ret = DenseRetriever(paper_chunks, model=shared_dense_model, offline=True)
        if shared_dense_model is None:
            shared_dense_model = dense_ret.model
        if dense_model_info is None:
            dense_model_info = dense_ret.model_info()
        bm25_ret = BM25Retriever(paper_chunks, k1=1.5, b=0.75)
        hybrid_ret = HybridRRFRetriever(paper_chunks, k_rrf=60)

        for q_entry in paper_questions:
            qid = q_entry["id"]
            qtext = q_entry["question"]
            d_rank = dense_ret.rank(qtext)
            b_rank = bm25_ret.rank(qtext)
            h_rank = hybrid_ret.fuse(d_rank, b_rank)
            rankings["dense"][qid] = d_rank
            rankings["bm25"][qid] = b_rank
            rankings["hybrid_rrf"][qid] = h_rank

    mapping_summary = validate_v2_mappings(questions_with_gold)

    eval_results = {
        arm: evaluate_v2_arm(questions_with_gold, rankings[arm], cutoffs=CUTOFFS)
        for arm in ("dense", "bm25", "hybrid_rrf")
    }
    for arm, res in eval_results.items():
        agg = res["aggregate"]
        if (
            agg["n_total_questions"] != 60
            or agg["n_answerable"] != 50
            or agg["n_unanswerable"] != 10
        ):
            raise AssertionError(f"Unexpected question counts for {arm}: {agg}")

    total_chunks = sum(chunk_counts_by_paper.values())
    by_paper = _compute_group_metrics(eval_results, questions_with_gold, "paper_id")
    by_type = _compute_group_metrics(eval_results, questions_with_gold, "type")

    v2_payload = {
        "run_metadata": {
            "experiment_type": "exploratory_paper_scoped_v2",
            "is_exploratory": True,
            "is_preregistered_gate1": False,
            "scope": "per_paper_isolated_v2_index",
            "retrieval_text_field": "text (Section: <section>[ > <subsection>]\\n\\n<cleaned_text>)",
            "evidence_text_field": "evidence_text (unaltered substring with char_start/char_end)",
            "note": (
                "EXPLORATORY PAPER-SCOPED V2 EXPERIMENT ONLY. Evaluates SectionParserV2 + PaperChunkerV2 "
                "on the same 5 papers and 60 questions inspected during error analysis. NOT official Gate 1."
            ),
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "paper_json_paths": [str(p).replace("\\", "/") for p in sorted(paths)],
            "pdf_paths": {pid: str(p).replace("\\", "/") for pid, p in sorted(paper_pdf_map.items())},
            "chunking_config": get_chunking_config(),
            "chunk_counts_by_paper": chunk_counts_by_paper,
            "total_chunks": total_chunks,
            "dense_model_info": dense_model_info,
            "bm25_config": {"k1": 1.5, "b": 0.75, "tokenizer": r"[a-z0-9]+"},
            "rrf_config": {"k_rrf": 60},
            "cutoffs": list(CUTOFFS),
            "mapping_validation": mapping_summary,
            "validation_summary": val_summary,
        },
        "gold_chunk_mappings": [
            {
                "id": q["id"],
                "paper_id": q["paper_id"],
                "answerable": q["answerable"],
                "mapped_spans": q["mapped_spans"],
            }
            for q in questions_with_gold
        ],
        "rankings": rankings,
        "evaluation": eval_results,
        "by_paper": by_paper,
        "by_type": by_type,
    }

    v1_payload = json.loads(Path(v1_results_path).read_text(encoding="utf-8"))
    comparison = compare_v1_and_v2(v1_payload, v2_payload, questions_with_gold)

    # Create output directory and write deliverables only after all validations succeed
    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "gate1_v2_results.json").write_text(
        json.dumps(v2_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "mapping_validation.json").write_text(
        json.dumps(mapping_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_path / "v1_vs_v2_comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write V2 summary Markdown
    md_summary = [
        "# Exploratory Paper-Scoped V2 Retrieval Summary",
        "",
        "> **Scope Notice:** Exploratory evaluation of `SectionParserV2` + `PaperChunkerV2` on the 5 benchmark papers (`60` questions: `50` answerable, `10` unanswerable). This is **not** the preregistered official Gate 1 evaluation.",
        "",
        f"- **Corpus:** 5 papers, `{total_chunks}` V2 chunks (`{chunk_counts_by_paper}`)",
        f"- **Retrieval text field:** `chunk['text']` (`Section: <section>[ > <subsection>]\\n\\n<cleaned_text>`)",
        f"- **Gold Mapping:** `{mapping_summary['n_mapped_spans']}/{mapping_summary['n_gold_spans']}` spans mapped (`0` unmapped; `{mapping_summary['match_type_counts']}`)",
        "",
        "## Retrieval Results by Arm & Cutoff",
        "",
        "| Arm | Cutoff | All-Gold Recall | First-Gold Recall | Mean Span Recall | All-Gold MRR | First-Gold MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ("dense", "bm25", "hybrid_rrf"):
        ag = eval_results[arm]["aggregate"]
        for k in CUTOFFS:
            key = f"@{k}"
            md_summary.append(
                f"| `{arm}` | `{key}` | {ag['all_gold_recall'][key]:.4f} | "
                f"{ag['first_gold_recall'][key]:.4f} | {ag['mean_span_recall'][key]:.4f} | "
                f"{ag['all_gold_mrr']:.4f} | {ag['first_gold_mrr']:.4f} |"
            )
    md_summary.extend([
        "",
        "## Per-Paper All-Gold Recall @8 & MRR",
        "",
        "| Paper | Answerable | Dense R@8 (MRR) | BM25 R@8 (MRR) | Hybrid RRF R@8 (MRR) |",
        "|---|---:|---:|---:|---:|",
    ])
    for pid, pinfo in sorted(by_paper.items()):
        a = pinfo["arms"]
        md_summary.append(
            f"| `{pid}` | {pinfo['n_answerable']} | "
            f"{a['dense']['all_gold_recall_at_8']:.4f} ({a['dense']['all_gold_mrr']:.4f}) | "
            f"{a['bm25']['all_gold_recall_at_8']:.4f} ({a['bm25']['all_gold_mrr']:.4f}) | "
            f"{a['hybrid_rrf']['all_gold_recall_at_8']:.4f} ({a['hybrid_rrf']['all_gold_mrr']:.4f}) |"
        )
    (out_path / "gate1_v2_summary.md").write_text("\n".join(md_summary) + "\n", encoding="utf-8")

    # Write V1 vs V2 comparison Markdown
    md_comp = [
        "# Exploratory V1 vs. V2 Paper-Scoped Retrieval Comparison",
        "",
        "> **Exploratory Notice:** Non-confirmatory comparison on the same 5 papers (`60` questions) inspected during error analysis. Official global-corpus Gate 1 remains `FAIL`.",
        "",
        "## 1. Aggregate Comparison",
        "",
        "| Retrieval method | Metric | V1 (170 chunks) | V2 (221 chunks) | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    for row in comparison["summary_table"]:
        parts = row["label"].split(" ", 1)
        md_comp.append(
            f"| {parts[0]} | {parts[1]} | {row['v1']:.4f} | {row['v2']:.4f} | {row['diff']:+.4f} |"
        )

    md_comp.extend([
        "",
        "## 2. Exploratory Paired Bootstrap (V2 - V1, 1,000 resamples, seed=42)",
        "",
        "| Comparison | V1 | V2 | Diff | 95% Linear-Percentile CI |",
        "|---|---:|---:|---:|---|",
    ])
    for name, bs in comparison["exploratory_paired_bootstrap"].items():
        md_comp.append(
            f"| `{name}` | {bs['v1_recall']:.4f} | {bs['v2_recall']:.4f} | "
            f"{bs['difference']:+.4f} | `[{bs['ci_lower']:.4f}, {bs['ci_upper']:.4f}]` |"
        )

    md_comp.extend([
        "",
        "## 3. Question-Level Changes at @8",
        "",
    ])
    for arm in ("dense", "bm25", "hybrid_rrf"):
        deltas = comparison["question_deltas_at_8"][arm]
        md_comp.append(f"### `{arm}`")
        md_comp.append(f"- **Fixed at @8 ({len(deltas['fixed_at_8'])}):** {deltas['fixed_at_8']}")
        md_comp.append(f"- **Regressed at @8 ({len(deltas['regressed_at_8'])}):** {deltas['regressed_at_8']}")
        md_comp.append("")

    (out_path / "v1_vs_v2_comparison.md").write_text("\n".join(md_comp) + "\n", encoding="utf-8")

    return {"v2": v2_payload, "comparison": comparison}


if __name__ == "__main__":
    res = run_paper_scoped_v2_experiment()
    for arm_name in ("dense", "bm25", "hybrid_rrf"):
        print(arm_name, res["v2"]["evaluation"][arm_name]["aggregate"])
