"""
Exploratory Paper-Scoped Retrieval Experiment (debug/run_paper_scoped_gate1.py).

Ranks each question against ONLY its own paper's chunks using per-paper
Dense, BM25, and Hybrid RRF indices. This is an exploratory diagnostic,
NOT the preregistered global-corpus Gate 1 benchmark.
"""
import glob
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmark.retrieval.bm25 import BM25Retriever
from benchmark.retrieval.corpus import build_paper_chunks, get_chunking_config
from benchmark.retrieval.dense import DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import (
    evaluate_gate1_arm,
    map_gold_span_to_chunks,
    parse_extracted_blocks,
)
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files

CUTOFFS = (1, 3, 5, 8, 10)
DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
DEFAULT_OUT_DIR = Path("benchmark/outputs/exploratory_paper_scoped")


def run_paper_scoped_experiment(
    paper_json_paths: list[str] | None = None,
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> dict:
    """Run independent per-paper Dense, BM25, and Hybrid RRF retrieval and aggregate metrics."""
    paths = paper_json_paths or sorted(glob.glob("benchmark/papers/*.json"))
    if len(paths) != 5:
        raise RuntimeError(f"Expected 5 paper JSON files in benchmark/papers/, found {len(paths)}: {paths}")

    errors, val_summary = validate_files(paths, pilot=False)
    if errors:
        raise ValueError(f"Annotation validation failed with {len(errors)} error(s): {errors}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / "gate1_results.json"
    report_file = out_path / "gate1_summary.md"
    if results_file.exists() or report_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing exploratory output files in {out_path}."
        )

    pdf_dir_path = Path(pdf_dir)
    paper_pdf_map: dict[str, Path] = {}
    chunk_counts_by_paper: dict[str, int] = {}
    questions_with_gold: list[dict] = []
    rankings: dict[str, dict[str, list[dict]]] = {"dense": {}, "bm25": {}, "hybrid_rrf": {}}

    shared_dense_model = None
    dense_model_info = None

    for jp in sorted(paths):
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        pdf_path = resolve_pdf_for_paper(pid, pdf_dir_path)
        paper_pdf_map[pid] = pdf_path

        ext_text = read_canonical_text(pdata["extracted_text_path"])
        blocks = parse_extracted_blocks(ext_text)
        paper_chunks = build_paper_chunks(pid, pdf_path)
        chunk_counts_by_paper[pid] = len(paper_chunks)

        # Build independent per-paper indices
        dense_ret = DenseRetriever(paper_chunks, model=shared_dense_model, offline=True)
        if shared_dense_model is None:
            shared_dense_model = dense_ret.model
            dense_model_info = dense_ret.model_info()
        bm25_ret = BM25Retriever(paper_chunks, k1=1.5, b=0.75)
        hybrid_ret = HybridRRFRetriever(paper_chunks, k_rrf=60)

        for q in pdata["questions"]:
            mapped_spans = []
            if q["answerable"]:
                for field in ("gold_direct", "gold_supporting"):
                    for sp in q[field]:
                        m = map_gold_span_to_chunks(pid, sp, blocks, paper_chunks)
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

            qid = q["id"]
            qtext = q["question"]
            d_rank = dense_ret.rank(qtext)
            b_rank = bm25_ret.rank(qtext)
            h_rank = hybrid_ret.fuse(d_rank, b_rank)
            rankings["dense"][qid] = d_rank
            rankings["bm25"][qid] = b_rank
            rankings["hybrid_rrf"][qid] = h_rank

    eval_results = {
        arm: evaluate_gate1_arm(questions_with_gold, rankings[arm], cutoffs=CUTOFFS)
        for arm in ("dense", "bm25", "hybrid_rrf")
    }

    for arm, res in eval_results.items():
        agg = res["aggregate"]
        if (
            agg["n_total_questions"] != 60
            or agg["n_answerable"] != 50
            or agg["n_unanswerable"] != 10
        ):
            raise AssertionError(
                f"Unexpected question counts for arm '{arm}': "
                f"total={agg['n_total_questions']}, answerable={agg['n_answerable']}, "
                f"unanswerable={agg['n_unanswerable']} (expected 60 / 50 / 10)."
            )

    total_chunks = sum(chunk_counts_by_paper.values())
    payload = {
        "run_metadata": {
            "experiment_type": "exploratory_paper_scoped",
            "is_exploratory": True,
            "is_preregistered_gate1": False,
            "scope": "per_paper_isolated_index",
            "note": (
                "EXPLORATORY PAPER-SCOPED EXPERIMENT ONLY. Each paper was indexed and ranked "
                "independently against its own chunks. Do NOT report as the preregistered "
                "global-corpus Gate 1 result or compute an official Gate 1 PASS/FAIL status."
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
    }

    results_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Exploratory Paper-Scoped Retrieval Summary",
        "",
        "> **Notice:** This is an **exploratory paper-scoped experiment** (each paper indexed and ranked independently against its own chunks). It is **not** a replication of the frozen global-corpus Gate 1 protocol, and no official Gate 1 PASS/FAIL decision is computed or reported.",
        "",
        f"**Corpus:** {len(chunk_counts_by_paper)} papers, {total_chunks} total chunks (`{chunk_counts_by_paper}`)",
        f"**Questions:** 60 total (`50` answerable, `10` unanswerable)",
        "",
        "## All-Gold Recall, First-Gold Recall, Mean Span Recall, and MRR by Cutoff",
        "",
        "| Arm | Cutoff | All-Gold Recall | First-Gold Recall | Mean Span Recall | All-Gold MRR | First-Gold MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ("dense", "bm25", "hybrid_rrf"):
        ag = eval_results[arm]["aggregate"]
        for k in CUTOFFS:
            key = f"@{k}"
            md_lines.append(
                f"| `{arm}` | `{key}` | {ag['all_gold_recall'][key]:.4f} | "
                f"{ag['first_gold_recall'][key]:.4f} | {ag['mean_span_recall'][key]:.4f} | "
                f"{ag['all_gold_mrr']:.4f} | {ag['first_gold_mrr']:.4f} |"
            )

    report_file.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run_paper_scoped_experiment()
    for arm_name in ("dense", "bm25", "hybrid_rrf"):
        print(arm_name, result["evaluation"][arm_name]["aggregate"])
