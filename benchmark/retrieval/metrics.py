"""
Gold-span-to-chunk mapping and Gate 1 retrieval metrics (per 05_frozen_preregistration.md).
"""
import re

from app.config import CHUNK_OVERLAP, CHUNK_SIZE

BLOCK_HEADER_RE = re.compile(r"Section: ([a-z0-9_]+) \| Page: ([1-9]\d*)\n")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_chunk_prefix(chunk_text: str, section: str) -> str:
    prefix = f"Section: {section}\n\n"
    return chunk_text[len(prefix):] if chunk_text.startswith(prefix) else chunk_text


def parse_extracted_blocks(ext_text: str) -> list[dict]:
    """Parse canonical extracted text into (section, page, body_start, body_end, body_text) blocks."""
    matches = [
        m
        for m in BLOCK_HEADER_RE.finditer(ext_text)
        if m.start() == 0 or (m.start() >= 2 and ext_text[m.start() - 2 : m.start()] == "\n\n")
    ]
    blocks = []
    for idx, m in enumerate(matches):
        body_start = m.end()
        body_end = matches[idx + 1].start() - 2 if idx + 1 < len(matches) else len(ext_text)
        blocks.append({
            "section": m.group(1),
            "page": int(m.group(2)),
            "header_start": m.start(),
            "body_start": body_start,
            "body_end": body_end,
            "body_text": ext_text[body_start:body_end],
        })
    return blocks


def map_gold_span_to_chunks(
    paper_id: str,
    span: dict,
    blocks: list[dict],
    chunks: list[dict],
) -> dict:
    """
    Map a global [start, end) gold span to ALL matching chunk_ids in the same (section, page) block.
    Handles PaperChunker whitespace collapsing and CHUNK_OVERLAP duplication.
    """
    start, end, quote = span["start"], span["end"], span["quote"]
    target_block = next(
        (b for b in blocks if b["body_start"] <= start and end <= b["body_end"]),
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
            "match_type": "unmapped_block",
        }

    section = target_block["section"]
    page = target_block["page"]
    block_chunks = sorted(
        (c for c in chunks if c["paper_id"] == paper_id and c["section"] == section and c["page"] == page),
        key=lambda c: c["chunk_index"],
    )
    norm_quote = _norm_ws(quote)
    exact_hits = []
    for c in block_chunks:
        norm_body = _norm_ws(_strip_chunk_prefix(c["text"], section))
        if norm_quote and norm_quote in norm_body:
            exact_hits.append(c["chunk_id"])

    if exact_hits:
        return {
            "quote": quote,
            "start": start,
            "end": end,
            "section": section,
            "page": page,
            "matched_chunk_ids": exact_hits,
            "match_type": "exact_normalized",
        }

    # Fallback for quotes straddling a chunk boundary within the same (section, page) block
    rel_start = start - target_block["body_start"]
    rel_end = end - target_block["body_start"]
    prefix_words = len(target_block["body_text"][:rel_start].split())
    span_words = len(target_block["body_text"][rel_start:rel_end].split())
    q_w_start = prefix_words
    q_w_end = prefix_words + max(1, span_words)

    block_words = target_block["body_text"].split()
    boundary_hits = []
    w_pos = 0
    chunk_ptr = 0
    while w_pos < len(block_words) and chunk_ptr < len(block_chunks):
        w_end = min(w_pos + CHUNK_SIZE, len(block_words))
        if len(" ".join(block_words[w_pos:w_end]).strip()) >= 20:
            cid = block_chunks[chunk_ptr]["chunk_id"]
            if not (w_end <= q_w_start or w_pos >= q_w_end):
                boundary_hits.append(cid)
            chunk_ptr += 1
        if w_end == len(block_words):
            break
        w_pos = w_end - CHUNK_OVERLAP

    return {
        "quote": quote,
        "start": start,
        "end": end,
        "section": section,
        "page": page,
        "matched_chunk_ids": boundary_hits,
        "match_type": "boundary_overlap" if boundary_hits else "unmapped",
    }


def evaluate_gate1_arm(
    questions_with_gold: list[dict],
    rankings_by_qid: dict[str, list[dict]],
    cutoffs: tuple[int, ...] = (1, 3, 5, 8, 10),
) -> dict:
    """
    Evaluate one retrieval arm across all questions.
    Unanswerable questions are excluded from recall denominators and audited separately.
    """
    per_question = {}
    answerable_rows = []
    unanswerable_rows = []

    for q in questions_with_gold:
        qid = q["id"]
        ranking = rankings_by_qid.get(qid, [])
        ranked_cids = [item["chunk_id"] for item in ranking]

        if not q["answerable"]:
            row = {
                "id": qid,
                "paper_id": q["paper_id"],
                "type": q["type"],
                "answerable": False,
                "top_10_chunk_ids": ranked_cids[:10],
                "top_1_score": ranking[0]["score"] if ranking else None,
            }
            per_question[qid] = row
            unanswerable_rows.append(row)
            continue

        span_sets = [set(m["matched_chunk_ids"]) for m in q["mapped_spans"]]
        all_gold_cids = set().union(*span_sets) if span_sets else set()

        # First-gold rank and All-gold completion rank
        first_gold_rank = next(
            (pos for pos, cid in enumerate(ranked_cids, start=1) if cid in all_gold_cids),
            None,
        )
        all_gold_rank = None
        if span_sets and all(bool(s) for s in span_sets):
            per_span_best = [
                next((pos for pos, cid in enumerate(ranked_cids, start=1) if cid in s), None)
                for s in span_sets
            ]
            if all(r is not None for r in per_span_best):
                all_gold_rank = max(per_span_best)

        cutoff_metrics = {}
        for k in cutoffs:
            top_k = set(ranked_cids[:k])
            if not span_sets:
                all_hit, first_hit, span_rec = 0.0, 0.0, 0.0
            else:
                hits = [1 if (top_k & s) else 0 for s in span_sets]
                all_hit = 1.0 if all(hits) else 0.0
                first_hit = 1.0 if any(hits) else 0.0
                span_rec = sum(hits) / len(span_sets)
            cutoff_metrics[f"@{k}"] = {
                "all_gold_hit": all_hit,
                "first_gold_hit": first_hit,
                "span_recall": round(span_rec, 4),
                "top_k_chunk_ids": ranked_cids[:k],
            }

        row = {
            "id": qid,
            "paper_id": q["paper_id"],
            "type": q["type"],
            "answerable": True,
            "num_gold_spans": len(span_sets),
            "all_gold_chunk_ids": sorted(all_gold_cids),
            "first_gold_rank": first_gold_rank,
            "all_gold_rank": all_gold_rank,
            "cutoffs": cutoff_metrics,
        }
        per_question[qid] = row
        answerable_rows.append(row)

    n_ans = len(answerable_rows)
    agg = {
        "n_total_questions": len(questions_with_gold),
        "n_answerable": n_ans,
        "n_unanswerable": len(unanswerable_rows),
        "all_gold_recall": {},
        "first_gold_recall": {},
        "mean_span_recall": {},
        "all_gold_mrr": 0.0,
        "first_gold_mrr": 0.0,
    }
    if n_ans > 0:
        for k in cutoffs:
            key = f"@{k}"
            agg["all_gold_recall"][key] = round(
                sum(r["cutoffs"][key]["all_gold_hit"] for r in answerable_rows) / n_ans, 4
            )
            agg["first_gold_recall"][key] = round(
                sum(r["cutoffs"][key]["first_gold_hit"] for r in answerable_rows) / n_ans, 4
            )
            agg["mean_span_recall"][key] = round(
                sum(r["cutoffs"][key]["span_recall"] for r in answerable_rows) / n_ans, 4
            )
        agg["all_gold_mrr"] = round(
            sum((1.0 / r["all_gold_rank"]) if r["all_gold_rank"] else 0.0 for r in answerable_rows) / n_ans,
            4,
        )
        agg["first_gold_mrr"] = round(
            sum((1.0 / r["first_gold_rank"]) if r["first_gold_rank"] else 0.0 for r in answerable_rows) / n_ans,
            4,
        )

    return {"aggregate": agg, "per_question": per_question}
