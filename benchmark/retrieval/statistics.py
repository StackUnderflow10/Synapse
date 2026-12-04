"""
Gate 1 paired bootstrap statistical analysis (per docs/review/05_frozen_preregistration.md).
Comparison: Hybrid RRF All-Gold Recall @8 - Dense All-Gold Recall @5.
"""
import math

import numpy as np


def _validate_binary_hit(value: object, context: str) -> float:
    """Validate that a hit observation is finite and strictly binary (0 or 1)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"Malformed binary hit for {context}: expected numeric 0 or 1, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite binary hit for {context}: {value!r}.")
    if fval not in (0.0, 1.0):
        raise ValueError(f"Out-of-range binary hit for {context}: expected 0 or 1, got {fval}.")
    return fval


def _compute_raw_bootstrap(
    hybrid_hits: list[float],
    dense_hits: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    if len(hybrid_hits) != len(dense_hits):
        raise ValueError(
            f"Paired hit lists must have equal length ({len(hybrid_hits)} != {len(dense_hits)})."
        )
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}.")

    validated_h = [_validate_binary_hit(v, f"hybrid_hits[{i}]") for i, v in enumerate(hybrid_hits)]
    validated_d = [_validate_binary_hit(v, f"dense_hits[{i}]") for i, v in enumerate(dense_hits)]

    n = len(validated_h)
    base_meta = {
        "n_paired_questions": n,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "ci_method": "percentile_95_linear",
        "percentile_method": "linear",
        "numpy_version": np.__version__,
    }
    if n == 0:
        return {
            **base_meta,
            "hybrid_rrf_at_8_recall": None,
            "dense_at_5_recall": None,
            "recall_diff": None,
            "ci_lower": None,
            "ci_upper": None,
        }

    h_arr = np.asarray(validated_h, dtype=np.float64)
    d_arr = np.asarray(validated_d, dtype=np.float64)
    diffs = h_arr - d_arr

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_diffs[b] = float(np.mean(diffs[idx]))

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5], method="linear")
    return {
        **base_meta,
        "hybrid_rrf_at_8_recall": float(np.mean(h_arr)),
        "dense_at_5_recall": float(np.mean(d_arr)),
        "recall_diff": float(np.mean(diffs)),
        "ci_lower": float(ci_low),
        "ci_upper": float(ci_high),
    }


def paired_bootstrap_recall_diff(
    hybrid_hits: list[float],
    dense_hits: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Compute 1,000-resample paired bootstrap 95% linear-percentile CI for (hybrid - dense).
    Values are rounded to 6 decimals only for serialized output.
    """
    raw = _compute_raw_bootstrap(hybrid_hits, dense_hits, n_resamples=n_resamples, seed=seed)
    if raw["n_paired_questions"] == 0:
        return raw
    return {
        **raw,
        "hybrid_rrf_at_8_recall": round(raw["hybrid_rrf_at_8_recall"], 6),
        "dense_at_5_recall": round(raw["dense_at_5_recall"], 6),
        "recall_diff": round(raw["recall_diff"], 6),
        "ci_lower": round(raw["ci_lower"], 6),
        "ci_upper": round(raw["ci_upper"], 6),
    }


def paired_bootstrap_gate1(
    hybrid_eval: dict,
    dense_eval: dict,
    n_resamples: int = 1000,
    seed: int = 42,
    pilot: bool = False,
) -> dict:
    """
    Evaluate Gate 1 preregistered acceptance criteria from evaluate_gate1_arm() outputs.
    Validates complete question-set identity (including unanswerable questions),
    excludes unanswerable questions from the recall denominator, and evaluates
    acceptance thresholds on unrounded floating-point values before serialization rounding.
    """
    if not isinstance(hybrid_eval, dict) or "per_question" not in hybrid_eval:
        raise ValueError("Malformed hybrid_eval: missing 'per_question'.")
    if not isinstance(dense_eval, dict) or "per_question" not in dense_eval:
        raise ValueError("Malformed dense_eval: missing 'per_question'.")

    h_pq = hybrid_eval["per_question"]
    d_pq = dense_eval["per_question"]
    if not isinstance(h_pq, dict) or not isinstance(d_pq, dict):
        raise ValueError("Malformed evaluation: 'per_question' must be a dict.")

    h_all_ids = sorted(h_pq.keys())
    d_all_ids = sorted(d_pq.keys())
    if h_all_ids != d_all_ids:
        missing_in_dense = sorted(set(h_all_ids) - set(d_all_ids))
        missing_in_hybrid = sorted(set(d_all_ids) - set(h_all_ids))
        raise ValueError(
            f"Question IDs do not match between arms: missing_in_dense={missing_in_dense}, "
            f"missing_in_hybrid={missing_in_hybrid}"
        )

    hybrid_hits: list[float] = []
    dense_hits: list[float] = []
    for qid in h_all_ids:
        h_row = h_pq[qid]
        d_row = d_pq[qid]
        if not isinstance(h_row, dict) or not isinstance(d_row, dict):
            raise ValueError(f"Malformed question row for '{qid}': expected dict.")
        if "answerable" not in h_row or not isinstance(h_row["answerable"], bool):
            raise ValueError(f"Malformed or missing boolean 'answerable' in hybrid_eval for '{qid}'.")
        if "answerable" not in d_row or not isinstance(d_row["answerable"], bool):
            raise ValueError(f"Malformed or missing boolean 'answerable' in dense_eval for '{qid}'.")
        if h_row["answerable"] != d_row["answerable"]:
            raise ValueError(
                f"Inconsistent 'answerable' flag for '{qid}': hybrid={h_row['answerable']} vs dense={d_row['answerable']}."
            )

        if not h_row["answerable"]:
            continue

        try:
            h_raw = h_row["cutoffs"]["@8"]["all_gold_hit"]
            d_raw = d_row["cutoffs"]["@5"]["all_gold_hit"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Malformed cutoff metrics for question '{qid}': {exc}") from exc

        hybrid_hits.append(_validate_binary_hit(h_raw, f"hybrid_eval[{qid}].@8"))
        dense_hits.append(_validate_binary_hit(d_raw, f"dense_eval[{qid}].@5"))

    raw_stats = _compute_raw_bootstrap(
        hybrid_hits,
        dense_hits,
        n_resamples=n_resamples,
        seed=seed,
    )

    if raw_stats["n_paired_questions"] == 0:
        return {
            **raw_stats,
            "comparison": "hybrid_rrf@8 - dense@5",
            "criteria": {
                "hybrid_rrf_at_8_ge_0_90": None,
                "improvement_ge_0_08": None,
                "ci_lower_gt_0": None,
            },
            "status": "NOT_EVALUABLE",
            "status_reason": "No answerable questions available for paired bootstrap.",
        }

    # Evaluate acceptance thresholds on exact unrounded floating-point values
    c1 = bool(raw_stats["hybrid_rrf_at_8_recall"] >= 0.90)
    c2 = bool(raw_stats["recall_diff"] >= 0.08)
    c3 = bool(raw_stats["ci_lower"] > 0.0)
    all_criteria_met = c1 and c2 and c3

    if pilot:
        status = "NOT_EVALUABLE"
        reason = (
            "Pilot-only corpus (2 papers, 14 answerable questions): not an official Gate 1 "
            "evaluation; criteria flags below are informational only."
        )
    else:
        status = "PASS" if all_criteria_met else "FAIL"
        reason = (
            "All three preregistered Gate 1 acceptance criteria satisfied."
            if all_criteria_met
            else "One or more preregistered Gate 1 acceptance criteria failed."
        )

    return {
        "n_paired_questions": raw_stats["n_paired_questions"],
        "hybrid_rrf_at_8_recall": round(raw_stats["hybrid_rrf_at_8_recall"], 6),
        "dense_at_5_recall": round(raw_stats["dense_at_5_recall"], 6),
        "recall_diff": round(raw_stats["recall_diff"], 6),
        "n_resamples": raw_stats["n_resamples"],
        "seed": raw_stats["seed"],
        "ci_method": raw_stats["ci_method"],
        "percentile_method": raw_stats["percentile_method"],
        "numpy_version": raw_stats["numpy_version"],
        "ci_lower": round(raw_stats["ci_lower"], 6),
        "ci_upper": round(raw_stats["ci_upper"], 6),
        "comparison": "hybrid_rrf@8 - dense@5",
        "criteria": {
            "hybrid_rrf_at_8_ge_0_90": c1,
            "improvement_ge_0_08": c2,
            "ci_lower_gt_0": c3,
        },
        "status": status,
        "status_reason": reason,
    }
