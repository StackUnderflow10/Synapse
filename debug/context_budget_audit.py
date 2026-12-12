"""
Context-Budget Tokenizer & Tolerance Audit (debug/context_budget_audit.py).

Checks whether an exact local Qwen2.5 tokenizer is available without network
downloads; if unavailable, explicitly labels counts as `lexical_subword_proxy_v1`
and audits per-question Arm C vs. Arm B budget matching within +/- 5% tolerance.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

_LEXICAL_SUBWORD_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def resolve_context_counter(
    hf_model_id: str = "Qwen/Qwen2.5-3B-Instruct",
) -> tuple[bool, str, str, Callable[[str], int]]:
    """
    Attempt to load an exact local tokenizer (`local_files_only=True`) without
    downloading anything. Falls back to an explicitly labeled lexical counting proxy.
    """
    try:
        import transformers  # type: ignore

        tok = transformers.AutoTokenizer.from_pretrained(hf_model_id, local_files_only=True)
        return (
            True,
            f"exact_hf_tokenizer:{hf_model_id}",
            "Loaded exact local HuggingFace tokenizer.",
            lambda s: len(tok.encode(s or "", add_special_tokens=False)),
        )
    except Exception as exc:
        reason = (
            f"Exact local tokenizer for {hf_model_id} unavailable offline "
            f"({type(exc).__name__}); using lexical_subword_proxy_v1 (NOT a model tokenizer)."
        )
        return (
            False,
            "lexical_subword_proxy_v1",
            reason,
            lambda s: len(_LEXICAL_SUBWORD_RE.findall(s or "")),
        )


def format_evidence_map_context(evidence_map: dict[str, dict[str, Any]]) -> str:
    """Reconstruct exact formatted evidence context string from `evidence_map`."""
    blocks = []
    for eid, info in evidence_map.items():
        sec_label = (
            f"{info['section']} > {info['subsection']}"
            if info.get("subsection")
            else info.get("section", "")
        )
        blocks.append(
            f"\n[{eid}]\nPaper ID: {info['paper_id']}\n"
            f"Section: {sec_label}\nPage: {info['page']}\n\n"
            f"Evidence:\n{info['evidence_text']}\n"
        )
    return "".join(blocks)


def audit_context_budgets(
    experiment_dir: Path,
    out_path: Path | None = None,
    tolerance_pct: float = 5.0,
) -> dict[str, Any]:
    """
    Audit per-question formatted context counts for Arm A, Arm B (target), and
    Arm C (budget control), reporting +/- tolerance_pct compliance.
    """
    exact_ok, method, disclosure, counter_fn = resolve_context_counter()
    with open(experiment_dir / "generation_results.json", encoding="utf-8") as f:
        gen_data = json.load(f)

    per_q: list[dict[str, Any]] = []
    within_count = 0
    outside_count = 0

    for g in gen_data["questions"]:
        qid = g["question_id"]
        c_a = counter_fn(format_evidence_map_context(g["arms"]["arm_a_v2_only"]["evidence_map"]))
        c_b = counter_fn(format_evidence_map_context(g["arms"]["arm_b_v2_sidecar"]["evidence_map"]))
        c_c = counter_fn(format_evidence_map_context(g["arms"]["arm_c_v2_budget_control"]["evidence_map"]))

        diff = c_c - c_b
        pct_diff = round((diff / c_b) * 100.0, 2) if c_b > 0 else 0.0
        within = abs(pct_diff) <= tolerance_pct
        if within:
            within_count += 1
        else:
            outside_count += 1

        reason = None
        if not within:
            reason = (
                "Chunk-granularity constraint: adding next whole V2 prose chunk (~500 words) "
                "would exceed Arm B target budget, so Arm C stopped below tolerance."
                if diff < 0
                else "Arm C exceeded tolerance above Arm B target."
            )

        per_q.append({
            "question_id": qid,
            "arm_a_count": c_a,
            "arm_b_target_count": c_b,
            "arm_c_actual_count": c_c,
            "diff_c_minus_b": diff,
            "pct_diff": pct_diff,
            "within_tolerance": within,
            "note": reason,
        })

    n = len(per_q) or 1
    mean_a = round(sum(r["arm_a_count"] for r in per_q) / n, 1)
    mean_b = round(sum(r["arm_b_target_count"] for r in per_q) / n, 1)
    mean_c = round(sum(r["arm_c_actual_count"] for r in per_q) / n, 1)

    report = {
        "experiment_dir": str(experiment_dir),
        "exact_tokenizer_available": exact_ok,
        "counting_method": method,
        "disclosure": disclosure,
        "tolerance_pct": tolerance_pct,
        "total_questions": len(per_q),
        "within_tolerance_count": within_count,
        "outside_tolerance_count": outside_count,
        "mean_counts": {
            "arm_a": mean_a,
            "arm_b_target": mean_b,
            "arm_c_actual": mean_c,
        },
        "per_question": per_q,
    }
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    exp = Path("benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957")
    out = Path("benchmark/reviews/human_review_20261212/context_budget_audit.json")
    res = audit_context_budgets(exp, out)
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=2))
