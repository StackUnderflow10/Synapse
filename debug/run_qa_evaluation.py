"""
Runner script for Synapse QA Evaluation v1.
Supports --limit N or --id <qa_id> for safe smoke testing before full runs.
"""
import argparse
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.evaluation.qa_evaluator import (
    QAEvaluator,
    load_chunk_snapshot,
    load_qa_dataset,
    save_evaluation_results,
)


def main():
    parser = argparse.ArgumentParser(description="Run Synapse QA Evaluation v1")
    parser.add_argument(
        "--dataset",
        default="debug/qa_evaluation_draft.json",
        help="Path to QA evaluation dataset JSON.",
    )
    parser.add_argument(
        "--snapshot",
        default="debug/stored_chunks_condition_B.json",
        help="Path to Condition B chunk snapshot JSON.",
    )
    parser.add_argument(
        "--output",
        default="debug/qa_evaluation_results.json",
        help="Output JSON path under debug/.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of examples (e.g., --limit 1 for smoke test).",
    )
    parser.add_argument(
        "--id",
        dest="example_id",
        default=None,
        help="Optional single example ID to run (e.g., --id qa_01).",
    )
    args = parser.parse_args()

    examples = load_qa_dataset(args.dataset)
    if args.example_id:
        examples = [ex for ex in examples if ex["id"] == args.example_id]
        if not examples:
            raise SystemExit(f"Example ID '{args.example_id}' not found in {args.dataset}")
    elif args.limit is not None:
        examples = examples[: args.limit]

    snapshot_chunks = load_chunk_snapshot(args.snapshot)
    evaluator = QAEvaluator(snapshot_chunks=snapshot_chunks)

    print(f"Running QA Evaluation on {len(examples)} example(s)...")
    report = evaluator.evaluate_dataset(examples)
    out_path = save_evaluation_results(report, args.output)

    agg = report["aggregate_metrics"]
    print("\n=== AGGREGATE METRICS ===")
    for k, v in agg.items():
        print(f"  {k}: {v}")

    print("\n=== PER-QUESTION SUMMARY ===")
    for r in report["results"]:
        j = r["provisional_llm_judge"]
        sa = r["source_alignment"]
        print(
            f"  {r['id']}: abstained={r['abstained']}, "
            f"cited={sa['cited_chunk_ids']}, "
            f"src_recall={sa['source_recall']}, "
            f"judge={j['judge_status']}, "
            f"fact_cov={j['facts_coverage_rate']}, "
            f"supported={j['supported_by_supplied_evidence']}"
        )
        if r["caveat"]:
            print(f"    [CAVEAT] {r['caveat']}")

    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
