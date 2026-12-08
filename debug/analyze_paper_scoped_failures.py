"""
Read-only failure analysis helper for the 5 Hybrid RRF @8 failures in
benchmark/outputs/exploratory_paper_scoped/gate1_results.json.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmark.retrieval.corpus import build_paper_chunks
from benchmark.run_gate1 import resolve_pdf_for_paper

FAILURE_QIDS = (
    "2111.08647_q05",
    "2111.08647_q06",
    "2111.08647_q07",
    "2212.10535_q03",
    "2212.10535_q04",
)
CUTOFFS = (1, 3, 5, 8, 10)
K_RRF = 60


def _rank_map(ranking: list[dict]) -> dict[str, int]:
    return {item["chunk_id"]: pos for pos, item in enumerate(ranking, start=1)}


def _score_map(ranking: list[dict]) -> dict[str, float]:
    return {item["chunk_id"]: item["score"] for item in ranking}


def collect_failure_details(
    scoped_results_path: Path = Path("benchmark/outputs/exploratory_paper_scoped/gate1_results.json"),
    official_results_path: Path = Path("benchmark/outputs/gate1_official/gate1_results.json"),
    pdf_dir: Path = Path("debug/paper_preflight/pdfs"),
) -> dict:
    scoped = json.loads(scoped_results_path.read_text(encoding="utf-8"))
    official = (
        json.loads(official_results_path.read_text(encoding="utf-8"))
        if official_results_path.is_file()
        else None
    )

    paper_docs = {}
    chunks_by_id = {}
    for pid in ("2111.08647", "2212.10535"):
        pdata = json.loads(Path(f"benchmark/papers/{pid}.json").read_text(encoding="utf-8"))
        paper_docs[pid] = {q["id"]: q for q in pdata["questions"]}
        pdf_path = resolve_pdf_for_paper(pid, pdf_dir)
        for c in build_paper_chunks(pid, pdf_path):
            chunks_by_id[c["chunk_id"]] = c

    mappings_by_qid = {m["id"]: m for m in scoped["gold_chunk_mappings"]}

    report = {}
    for qid in FAILURE_QIDS:
        pid = qid.split("_")[0]
        q_ann = paper_docs[pid][qid]
        q_map = mappings_by_qid[qid]

        d_rank_list = scoped["rankings"]["dense"][qid]
        b_rank_list = scoped["rankings"]["bm25"][qid]
        h_rank_list = scoped["rankings"]["hybrid_rrf"][qid]

        d_ranks = _rank_map(d_rank_list)
        b_ranks = _rank_map(b_rank_list)
        h_ranks = _rank_map(h_rank_list)
        d_scores = _score_map(d_rank_list)
        b_scores = _score_map(b_rank_list)
        h_scores = _score_map(h_rank_list)

        spans_detail = []
        all_gold_cids = set()
        for sp in q_map["mapped_spans"]:
            cids = sp["matched_chunk_ids"]
            all_gold_cids.update(cids)
            d_best = min((d_ranks[c] for c in cids), default=None)
            b_best = min((b_ranks[c] for c in cids), default=None)
            h_best = min((h_ranks[c] for c in cids), default=None)
            spans_detail.append({
                "gold_role": sp["gold_role"],
                "start": sp["start"],
                "end": sp["end"],
                "section": sp["section"],
                "page": sp["page"],
                "match_type": sp["match_type"],
                "quote": sp["quote"],
                "candidate_chunk_ids": cids,
                "dense_best_rank": d_best,
                "bm25_best_rank": b_best,
                "hybrid_best_rank": h_best,
            })

        cutoff_sat = {}
        for k in CUTOFFS:
            cutoff_sat[f"@{k}"] = {
                arm: scoped["evaluation"][arm]["per_question"][qid]["cutoffs"][f"@{k}"]["all_gold_hit"] == 1.0
                for arm in ("dense", "bm25", "hybrid_rrf")
            }

        gold_chunks_rrf = []
        for cid in sorted(all_gold_cids):
            dr = d_ranks[cid]
            br = b_ranks[cid]
            hr = h_ranks[cid]
            d_rrf = 1.0 / (K_RRF + dr)
            b_rrf = 1.0 / (K_RRF + br)
            gold_chunks_rrf.append({
                "chunk_id": cid,
                "section": chunks_by_id[cid]["section"],
                "page": chunks_by_id[cid]["page"],
                "word_count": len(chunks_by_id[cid]["text"].split()),
                "dense_rank": dr,
                "dense_score": round(d_scores[cid], 6),
                "bm25_rank": br,
                "bm25_score": round(b_scores[cid], 6),
                "dense_rrf": round(d_rrf, 6),
                "bm25_rrf": round(b_rrf, 6),
                "fused_score_calc": round(d_rrf + b_rrf, 6),
                "fused_score_logged": round(h_scores[cid], 6),
                "hybrid_rank": hr,
                "text": chunks_by_id[cid]["text"],
            })

        top_competing = []
        for pos, item in enumerate(h_rank_list[:8], start=1):
            cid = item["chunk_id"]
            dr = d_ranks[cid]
            br = b_ranks[cid]
            top_competing.append({
                "hybrid_rank": pos,
                "chunk_id": cid,
                "is_gold": cid in all_gold_cids,
                "section": chunks_by_id[cid]["section"],
                "page": chunks_by_id[cid]["page"],
                "word_count": len(chunks_by_id[cid]["text"].split()),
                "dense_rank": dr,
                "bm25_rank": br,
                "dense_rrf": round(1.0 / (K_RRF + dr), 6),
                "bm25_rrf": round(1.0 / (K_RRF + br), 6),
                "fused_score": round(item["score"], 6),
                "text": chunks_by_id[cid]["text"],
            })

        official_row = None
        if official is not None:
            official_row = {
                arm: {
                    "first_gold_rank": official["evaluation"][arm]["per_question"].get(qid, {}).get("first_gold_rank"),
                    "all_gold_rank": official["evaluation"][arm]["per_question"].get(qid, {}).get("all_gold_rank"),
                }
                for arm in ("dense", "bm25", "hybrid_rrf")
            }

        report[qid] = {
            "paper_id": pid,
            "type": q_ann["type"],
            "answerable": q_ann["answerable"],
            "question": q_ann["question"],
            "expected_answer": q_ann["expected_answer"],
            "spans": spans_detail,
            "cutoff_satisfaction": cutoff_sat,
            "gold_chunks_rrf": gold_chunks_rrf,
            "top_8_hybrid_chunks": top_competing,
            "official_global_ranks": official_row,
        }

    return report


if __name__ == "__main__":
    data = collect_failure_details()
    for qid, info in data.items():
        print("=" * 80)
        print(f"{qid} ({info['type']}) | Q: {info['question']}")
        print("Official global ranks:", info["official_global_ranks"])
        for i, sp in enumerate(info["spans"], 1):
            print(
                f"  Span {i} ({sp['gold_role']}, sec={sp['section']}, p={sp['page']}, {sp['match_type']}): "
                f"cids={sp['candidate_chunk_ids']} | D={sp['dense_best_rank']} B={sp['bm25_best_rank']} H={sp['hybrid_best_rank']}"
            )
        print("  Cutoff satisfaction:", info["cutoff_satisfaction"])
        for g in info["gold_chunks_rrf"]:
            print(
                f"  GOLD {g['chunk_id']} (sec={g['section']}, p={g['page']}, words={g['word_count']}): "
                f"D={g['dense_rank']} (rrf={g['dense_rrf']}), B={g['bm25_rank']} (rrf={g['bm25_rrf']}), "
                f"Fused={g['fused_score_calc']} -> H_rank={g['hybrid_rank']}"
            )
        for tc in info["top_8_hybrid_chunks"]:
            print(
                f"  TOP-{tc['hybrid_rank']} {tc['chunk_id']} (gold={tc['is_gold']}, sec={tc['section']}, p={tc['page']}, words={tc['word_count']}): "
                f"D={tc['dense_rank']}, B={tc['bm25_rank']}, Fused={tc['fused_score']}"
            )
