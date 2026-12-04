"""
Isolated Gate 1 Retrieval Benchmark Runner (benchmark/run_gate1.py).
Follows docs/review/05_frozen_preregistration.md without touching production ChromaDB.
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.corpus import build_benchmark_corpus, get_chunking_config
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import (
    evaluate_gate1_arm,
    map_gold_span_to_chunks,
    parse_extracted_blocks,
)
from benchmark.retrieval.statistics import paired_bootstrap_gate1
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files

EXPECTED_PILOT_CHUNK_COUNTS = {
    "2305.13062": 32,
    "2402.02998": 35,
}


def resolve_pdf_for_paper(paper_id: str, pdf_dir: Path) -> Path:
    matches = sorted(pdf_dir.glob(f"{paper_id}v*.pdf")) + sorted(pdf_dir.glob(f"{paper_id}.pdf"))
    if not matches:
        raise FileNotFoundError(f"No PDF found for paper_id={paper_id} in {pdf_dir}")
    # Prefer latest version suffix if multiple exist
    return matches[-1]


def run_gate1(
    paper_json_paths: list[str],
    pdf_dir: str | Path = "debug/paper_preflight/pdfs",
    out_dir: str | Path = "benchmark/outputs/gate1_pilot",
    pilot: bool = True,
    overwrite: bool = False,
    dense_model=None,
) -> dict:
    errors, val_summary = validate_files(paper_json_paths, pilot=pilot)
    if errors:
        raise ValueError(f"Annotation validation failed with {len(errors)} error(s): {errors}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / "gate1_results.json"
    report_file = out_path / "gate1_summary.md"
    if (results_file.exists() or report_file.exists()) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing outputs in {out_path}. Pass --overwrite to replace."
        )

    pdf_dir_path = Path(pdf_dir)
    paper_pdf_map: dict[str, Path] = {}
    paper_docs: dict[str, dict] = {}
    blocks_by_paper: dict[str, list[dict]] = {}

    for jp in paper_json_paths:
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        paper_docs[pid] = pdata
        paper_pdf_map[pid] = resolve_pdf_for_paper(pid, pdf_dir_path)
        ext_text = read_canonical_text(pdata["extracted_text_path"])
        blocks_by_paper[pid] = parse_extracted_blocks(ext_text)

    chunks = build_benchmark_corpus(paper_pdf_map)
    chunk_counts_by_paper = {
        pid: sum(1 for c in chunks if c["paper_id"] == pid) for pid in paper_docs
    }

    if pilot:
        for pid, expected_cnt in EXPECTED_PILOT_CHUNK_COUNTS.items():
            if pid in chunk_counts_by_paper and chunk_counts_by_paper[pid] != expected_cnt:
                raise RuntimeError(
                    f"Chunk count mismatch for {pid}: got {chunk_counts_by_paper[pid]}, expected {expected_cnt}"
                )

    # Map every gold span (gold_direct + gold_supporting) to all matching chunks
    questions_with_gold = []
    for pid in sorted(paper_docs):
        blocks = blocks_by_paper[pid]
        for q in paper_docs[pid]["questions"]:
            mapped_spans = []
            if q["answerable"]:
                for field in ("gold_direct", "gold_supporting"):
                    for sp in q[field]:
                        m = map_gold_span_to_chunks(pid, sp, blocks, chunks)
                        m["gold_role"] = field
                        mapped_spans.append(m)
            questions_with_gold.append({
                "id": q["id"],
                "paper_id": pid,
                "question": q["question"],
                "type": q["type"],
                "answerable": q["answerable"],
                "mapped_spans": mapped_spans,
            })

    # Initialize the 3 preregistered arms in memory
    dense_ret = DenseRetriever(chunks, model=dense_model, offline=True)
    bm25_ret = BM25Retriever(chunks, k1=1.5, b=0.75)
    hybrid_ret = HybridRRFRetriever(chunks, k_rrf=60)

    rankings = {"dense": {}, "bm25": {}, "hybrid_rrf": {}}
    for q in questions_with_gold:
        qid = q["id"]
        qtext = q["question"]
        d_rank = dense_ret.rank(qtext)
        b_rank = bm25_ret.rank(qtext)
        h_rank = hybrid_ret.fuse(d_rank, b_rank)
        rankings["dense"][qid] = d_rank
        rankings["bm25"][qid] = b_rank
        rankings["hybrid_rrf"][qid] = h_rank

    eval_results = {
        arm: evaluate_gate1_arm(questions_with_gold, rankings[arm], cutoffs=(1, 3, 5, 8, 10))
        for arm in ("dense", "bm25", "hybrid_rrf")
    }
    gate1_stats = paired_bootstrap_gate1(
        eval_results["hybrid_rrf"],
        eval_results["dense"],
        n_resamples=1000,
        seed=42,
        pilot=pilot,
    )

    payload = {
        "run_metadata": {
            "mode": "pilot" if pilot else "full",
            "is_pilot_smoke_test": pilot,
            "note": (
                "PILOT-ONLY SMOKE TEST (2 papers, 18 questions). Do NOT report as full Gate 1 results."
                if pilot
                else "Full Gate 1 run."
            ),
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "paper_json_paths": [str(p).replace("\\", "/") for p in paper_json_paths],
            "pdf_paths": {pid: str(p).replace("\\", "/") for pid, p in sorted(paper_pdf_map.items())},
            "chunking_config": get_chunking_config(),
            "chunk_counts_by_paper": chunk_counts_by_paper,
            "total_chunks": len(chunks),
            "dense_model_info": dense_ret.model_info(),
            "bm25_config": {"k1": 1.5, "b": 0.75, "tokenizer": r"[a-z0-9]+"},
            "rrf_config": {"k_rrf": 60},
            "bootstrap_config": {
                "n_resamples": 1000,
                "seed": 42,
                "ci_method": gate1_stats["ci_method"],
                "percentile_method": gate1_stats["percentile_method"],
                "numpy_version": gate1_stats["numpy_version"],
            },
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
        "gate1_acceptance": gate1_stats,
    }

    results_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# Gate 1 Retrieval Benchmark Summary ({'PILOT SMOKE TEST' if pilot else 'FULL'})",
        "",
        f"**Corpus:** {len(paper_docs)} papers, {len(chunks)} chunks (`{chunk_counts_by_paper}`)",
        f"**Questions:** {len(questions_with_gold)} total (`{eval_results['dense']['aggregate']['n_answerable']}` answerable, `{eval_results['dense']['aggregate']['n_unanswerable']}` unanswerable)",
        "",
        "| Arm | All-Gold R@1 | All-Gold R@3 | All-Gold R@5 | All-Gold R@8 | All-Gold R@10 | All-Gold MRR | First-Gold R@5 | First-Gold MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ("dense", "bm25", "hybrid_rrf"):
        ag = eval_results[arm]["aggregate"]
        md_lines.append(
            f"| `{arm}` | {ag['all_gold_recall']['@1']:.4f} | {ag['all_gold_recall']['@3']:.4f} | "
            f"{ag['all_gold_recall']['@5']:.4f} | {ag['all_gold_recall']['@8']:.4f} | "
            f"{ag['all_gold_recall']['@10']:.4f} | {ag['all_gold_mrr']:.4f} | "
            f"{ag['first_gold_recall']['@5']:.4f} | {ag['first_gold_mrr']:.4f} |"
        )
    md_lines.extend([
        "",
        "## Gate 1 Paired Bootstrap (`hybrid_rrf@8 - dense@5`, `1,000` resamples, `seed=42`, `percentile_95_linear`)",
        f"- **Status:** `{gate1_stats['status']}` — {gate1_stats['status_reason']}",
        f"- **Paired Answerable Questions:** `{gate1_stats['n_paired_questions']}`",
        f"- **Hybrid RRF @8 / Dense @5 / Diff:** `{gate1_stats['hybrid_rrf_at_8_recall']}` / `{gate1_stats['dense_at_5_recall']}` / `{gate1_stats['recall_diff']}`",
        f"- **95% Bootstrap CI:** `[{gate1_stats['ci_lower']}, {gate1_stats['ci_upper']}]`",
        f"- **Criteria Flags:** `{gate1_stats['criteria']}`",
    ])
    report_file.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Run isolated Synapse Gate 1 retrieval benchmark.")
    parser.add_argument("paths", nargs="*", help="Paper JSON files (defaults to benchmark/papers/*.json)")
    parser.add_argument("--pilot", action="store_true", help="Run in pilot mode.")
    parser.add_argument("--pdf-dir", default="debug/paper_preflight/pdfs", help="Directory containing candidate PDFs.")
    parser.add_argument("--out-dir", default="benchmark/outputs/gate1_pilot", help="Isolated output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files.")
    args = parser.parse_args()

    paths = args.paths or sorted(glob.glob("benchmark/papers/*.json"))
    if not paths:
        print("No benchmark paper JSON files found.", file=sys.stderr)
        sys.exit(2)

    payload = run_gate1(
        paths,
        pdf_dir=args.pdf_dir,
        out_dir=args.out_dir,
        pilot=args.pilot,
        overwrite=args.overwrite,
    )
    for arm in ("dense", "bm25", "hybrid_rrf"):
        print(arm, payload["evaluation"][arm]["aggregate"])


if __name__ == "__main__":
    main()
