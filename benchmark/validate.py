"""
Benchmark annotation validator (benchmark/validate.py).
Validates paper JSON files against benchmark/SCHEMA.md and 05_frozen_preregistration.md.
Does NOT import any retriever, embedding model, or LLM client.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark.text_integrity import (
    compute_canonical_sha256,
    is_valid_sha256_hex,
    read_canonical_text,
)

ALLOWED_TYPES = {
    "definition",
    "numeric_fact",
    "figure_specific",
    "table_specific",
    "equation",
    "multi_target",
    "comparison",
    "unanswerable",
}

FORBIDDEN_RETRIEVAL_KEYS = {
    "retrieved_passages",
    "retrieved_chunks",
    "top_k",
    "chunk_id",
    "chunk_ids",
    "distance",
    "score",
    "scores",
    "rank",
    "ranks",
    "rrf",
    "bm25",
    "selected_units",
    "selected_evidence_units",
    "citations",
}

REQUIRED_PAPER_KEYS = {"paper_id", "arxiv_id", "extracted_text_path", "questions"}
REQUIRED_QUESTION_KEYS = {
    "id",
    "question",
    "type",
    "gold_direct",
    "gold_supporting",
    "expected_answer",
    "answerable",
    "annotated_at",
}

MIN_PAPERS = 5
MIN_TOTAL_QUESTIONS = 40
MIN_UNANSWERABLE = 4
PILOT_MIN_PAPERS = 2
PILOT_MIN_TOTAL_QUESTIONS = 16
DEV_PAPER_ID = "1706.03762"
BLOCK_HEADER_RE = re.compile(r"Section: [a-z0-9_]+ \| Page: [1-9]\d*\n")


def find_structural_spans(ext_text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Identify actual generated section/page header spans ('Section: ... | Page: N\\n')
    and inter-block '\\n\\n' separator spans in canonical LF extracted text.
    """
    header_spans: list[tuple[int, int]] = []
    separator_spans: list[tuple[int, int]] = []
    for m in BLOCK_HEADER_RE.finditer(ext_text):
        pos = m.start()
        if pos == 0:
            header_spans.append((m.start(), m.end()))
        elif pos >= 2 and ext_text[pos - 2 : pos] == "\n\n":
            separator_spans.append((pos - 2, pos))
            header_spans.append((m.start(), m.end()))
    return header_spans, separator_spans


def _classify_overlap(a: int, b: int, c: int, d: int) -> str:
    if a == c and b == d:
        return "exact duplicate"
    if (a <= c and d <= b) or (c <= a and b <= d):
        return "containment"
    return "partial overlap"


def check_span_overlaps(direct_spans: list[dict], supporting_spans: list[dict]) -> list[str]:
    """
    Verify pairwise character-disjointness across gold_direct and gold_supporting
    under half-open [start, end) semantics: overlap iff max(a, c) < min(b, d).
    Adjacent spans (b == c or d == a) are allowed.
    """
    overlap_errors: list[str] = []

    for cat, spans in (("gold_direct", direct_spans), ("gold_supporting", supporting_spans)):
        for i in range(len(spans)):
            a, b = spans[i]["start"], spans[i]["end"]
            idx_i = spans[i].get("index", i)
            for j in range(i + 1, len(spans)):
                c, d = spans[j]["start"], spans[j]["end"]
                idx_j = spans[j].get("index", j)
                if max(a, c) < min(b, d):
                    kind = _classify_overlap(a, b, c, d)
                    overlap_errors.append(
                        f"intra-category {kind} within {cat}: {cat}[{idx_i}] [{a}:{b}) overlaps {cat}[{idx_j}] [{c}:{d})"
                    )

    for i, sp_d in enumerate(direct_spans):
        a, b = sp_d["start"], sp_d["end"]
        idx_d = sp_d.get("index", i)
        for j, sp_s in enumerate(supporting_spans):
            c, d = sp_s["start"], sp_s["end"]
            idx_s = sp_s.get("index", j)
            if max(a, c) < min(b, d):
                kind = _classify_overlap(a, b, c, d)
                overlap_errors.append(
                    f"cross-category {kind} between gold_direct[{idx_d}] [{a}:{b}) and gold_supporting[{idx_s}] [{c}:{d})"
                )

    return overlap_errors


def _scan_forbidden_keys(obj, path: str, errors: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_RETRIEVAL_KEYS:
                errors.append(f"{path}.{k}: forbidden retrieval-output key '{k}' found in annotation")
            _scan_forbidden_keys(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_forbidden_keys(item, f"{path}[{idx}]", errors)


def _extract_retrieval_paper_scope(path: str) -> tuple[set[str], str | None]:
    """Return exact paper_ids covered by a retrieval output and an optional diagnostic."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        return set(), f"{path}: failed to parse retrieval output JSON for paper scope ({exc})"

    if not isinstance(data, dict):
        return set(), f"{path}: retrieval output JSON root must be an object to determine paper scope"

    mapping_ids: set[str] = set()
    mappings = data.get("gold_chunk_mappings")
    if isinstance(mappings, list):
        for entry in mappings:
            if isinstance(entry, dict):
                pid = entry.get("paper_id")
                if isinstance(pid, str) and pid.strip():
                    mapping_ids.add(pid.strip())

    meta_ids: set[str] = set()
    run_meta = data.get("run_metadata")
    if isinstance(run_meta, dict):
        pj_paths = run_meta.get("paper_json_paths")
        if isinstance(pj_paths, list):
            for pj in pj_paths:
                if isinstance(pj, str) and pj.strip():
                    stem = Path(pj.strip()).stem
                    if stem:
                        meta_ids.add(stem)

    if mapping_ids and meta_ids and mapping_ids != meta_ids:
        return (
            mapping_ids | meta_ids,
            f"{path}: gold_chunk_mappings paper_ids {sorted(mapping_ids)} differ from "
            f"run_metadata.paper_json_paths stems {sorted(meta_ids)}; using union.",
        )
    if mapping_ids:
        return mapping_ids, None
    if meta_ids:
        return meta_ids, None
    return set(), (
        f"{path}: retrieval output has no identifiable paper scope "
        "(missing gold_chunk_mappings[].paper_id and run_metadata.paper_json_paths)"
    )


def _is_qa_generation_report(path: str) -> bool:
    """Return True if JSON matches the exploratory QA-generation report schema (not retrieval)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False

    if not isinstance(data, dict):
        return False
    if "rankings" in data or "gold_chunk_mappings" in data:
        return False
    summary = data.get("summary")
    return isinstance(summary, dict) and summary.get("experiment_type") in {
        "qa_generation_exploratory",
        "qa_generation_prompt_ablation",
    }


def _find_benchmark_retrieval_outputs() -> list[dict]:
    patterns = [
        "benchmark/**/*retrieval*.json",
        "benchmark/**/*results*.json",
        "eval/**/*retrieval*.json",
        "eval/**/*results*.json",
    ]
    found = []
    seen_paths: set[str] = set()
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            norm_p = os.path.normcase(os.path.normpath(p))
            if norm_p in seen_paths:
                continue
            seen_paths.add(norm_p)
            if _is_qa_generation_report(p):
                continue
            mtime = datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc)
            paper_ids, scope_note = _extract_retrieval_paper_scope(p)
            found.append({
                "path": p,
                "mtime": mtime,
                "paper_ids": paper_ids,
                "has_scope": bool(paper_ids),
                "scope_note": scope_note,
            })
    return found


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None


def _audit_git_file(file_path: str) -> dict:
    abs_path = Path(file_path).resolve()
    cwd_dir = Path.cwd().resolve()
    top = _run_git(["rev-parse", "--show-toplevel"], cwd=cwd_dir)
    if top is None or top.returncode != 0 or not top.stdout.strip():
        probe_dir = abs_path.parent if abs_path.parent.exists() else cwd_dir
        top = _run_git(["rev-parse", "--show-toplevel"], cwd=probe_dir)
    if top is None or top.returncode != 0 or not top.stdout.strip():
        return {
            "path": file_path,
            "git_available": False,
            "outside_repo": False,
            "tracked": False,
            "clean": None,
            "commit_count": 0,
            "latest_commit_cI": None,
            "warning": f"{file_path}: Git unavailable or non-Git directory; skipping Git timestamp audit.",
        }

    repo_root = Path(top.stdout.strip()).resolve()
    try:
        rel_path = abs_path.relative_to(repo_root).as_posix()
    except ValueError:
        return {
            "path": file_path,
            "git_available": True,
            "outside_repo": True,
            "tracked": False,
            "clean": None,
            "commit_count": 0,
            "latest_commit_cI": None,
            "warning": f"{file_path}: file is outside Git repository root '{repo_root}'.",
        }

    ls_res = _run_git(["ls-files", "--error-unmatch", "--", rel_path], cwd=repo_root)
    if ls_res is None:
        return {
            "path": file_path,
            "git_available": False,
            "outside_repo": False,
            "tracked": False,
            "clean": None,
            "commit_count": 0,
            "latest_commit_cI": None,
            "warning": f"{file_path}: Git command failed; skipping Git timestamp audit.",
        }
    tracked = ls_res.returncode == 0

    st_res = _run_git(["status", "--porcelain", "--", rel_path], cwd=repo_root)
    clean: bool | None = None if st_res is None or st_res.returncode != 0 else (st_res.stdout.strip() == "")

    log_res = _run_git(["log", "--follow", "--format=%cI", "--", rel_path], cwd=repo_root)
    commits = [ln.strip() for ln in log_res.stdout.splitlines() if ln.strip()] if (log_res and log_res.returncode == 0) else []

    return {
        "path": file_path,
        "git_available": True,
        "outside_repo": False,
        "tracked": tracked,
        "clean": clean,
        "commit_count": len(commits),
        "latest_commit_cI": commits[0] if commits else None,
        "warning": None,
    }


def validate_files(json_paths: list[str], pilot: bool = False) -> tuple[list[str], dict]:
    errors: list[str] = []
    warnings: list[str] = []
    git_audit: list[dict] = []
    text_integrity: list[dict] = []
    seen_qids: set[str] = set()
    seen_papers: set[str] = set()
    type_counts: dict[str, int] = {t: 0 for t in sorted(ALLOWED_TYPES)}
    total_questions = 0
    retrieval_files = _find_benchmark_retrieval_outputs()
    for rf in retrieval_files:
        if not rf["has_scope"]:
            msg = rf["scope_note"] or f"{rf['path']}: retrieval output has no identifiable paper scope"
            if pilot:
                warnings.append(msg)
            else:
                errors.append(msg)
        elif rf["scope_note"]:
            warnings.append(rf["scope_note"])

    for jp in json_paths:
        try:
            with open(jp, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            errors.append(f"{jp}: failed to parse JSON ({exc})")
            continue

        if not isinstance(data, dict):
            errors.append(f"{jp}: top-level JSON must be an object")
            continue

        raw_pid = data.get("paper_id")
        paper_id = raw_pid.strip() if isinstance(raw_pid, str) and raw_pid.strip() else None
        relevant_retrieval_files = (
            [rf for rf in retrieval_files if rf["has_scope"] and paper_id in rf["paper_ids"]]
            if paper_id is not None
            else []
        )

        audit = _audit_git_file(jp)
        file_warning = audit["warning"]

        if not audit["git_available"]:
            warnings.append(file_warning)
        elif audit["outside_repo"]:
            if pilot or not relevant_retrieval_files:
                warnings.append(file_warning)
            else:
                errors.append(f"{jp}: file is outside Git repository while retrieval outputs exist.")
        elif pilot:
            if not audit["tracked"] or not audit["clean"]:
                file_warning = f"{jp}: annotation file is untracked or has uncommitted changes (allowed in pilot mode)."
                warnings.append(file_warning)
            elif relevant_retrieval_files and audit["latest_commit_cI"]:
                commit_dt = datetime.fromisoformat(audit["latest_commit_cI"]).astimezone(timezone.utc)
                for rf in relevant_retrieval_files:
                    rf_path, rf_mtime = rf["path"], rf["mtime"]
                    if commit_dt >= rf_mtime:
                        errors.append(
                            f"{jp}: latest Git commit ({audit['latest_commit_cI']}) does not precede retrieval output '{rf_path}' ({rf_mtime.isoformat()})"
                        )
        else:
            if relevant_retrieval_files:
                if not audit["tracked"]:
                    errors.append(f"{jp}: full mode with retrieval outputs requires annotation file to be tracked in Git.")
                elif not audit["clean"]:
                    errors.append(f"{jp}: full mode with retrieval outputs requires annotation file to be clean (no uncommitted changes).")
                elif not audit["latest_commit_cI"]:
                    errors.append(f"{jp}: could not determine latest Git committer timestamp.")
                else:
                    commit_dt = datetime.fromisoformat(audit["latest_commit_cI"]).astimezone(timezone.utc)
                    for rf in relevant_retrieval_files:
                        rf_path, rf_mtime = rf["path"], rf["mtime"]
                        if commit_dt >= rf_mtime:
                            errors.append(
                                f"{jp}: latest Git commit ({audit['latest_commit_cI']}) does not precede retrieval output '{rf_path}' ({rf_mtime.isoformat()})"
                            )
            elif not audit["tracked"] or not audit["clean"]:
                file_warning = f"{jp}: annotation file is untracked or has uncommitted changes (no retrieval outputs exist yet)."
                warnings.append(file_warning)

        git_audit.append({
            "path": audit["path"],
            "tracked": audit["tracked"],
            "clean": audit["clean"],
            "commit_count": audit["commit_count"],
            "latest_commit_cI": audit["latest_commit_cI"],
            "warning": file_warning,
        })

        _scan_forbidden_keys(data, jp, errors)

        missing_top = REQUIRED_PAPER_KEYS - set(data.keys())
        if missing_top:
            errors.append(f"{jp}: missing top-level keys {sorted(missing_top)}")
            continue

        paper_id = data["paper_id"]
        if paper_id == DEV_PAPER_ID or data["arxiv_id"] == DEV_PAPER_ID:
            errors.append(f"{jp}: dev paper '{DEV_PAPER_ID}' is not allowed in held-out benchmark")
        seen_papers.add(paper_id)

        ext_path = data["extracted_text_path"]
        if not os.path.isfile(ext_path):
            errors.append(f"{jp}: extracted_text_path '{ext_path}' does not exist")
            continue

        ext_text = read_canonical_text(ext_path)
        header_spans, separator_spans = find_structural_spans(ext_text)
        computed_sha256 = compute_canonical_sha256(ext_text)
        expected_sha256 = data.get("extracted_text_sha256")
        if expected_sha256 is None:
            ti_status = "missing"
            if pilot:
                warnings.append(f"{jp}: missing extracted_text_sha256 (allowed in pilot mode).")
            else:
                errors.append(f"{jp}: missing required field 'extracted_text_sha256'.")
        elif not is_valid_sha256_hex(expected_sha256):
            ti_status = "invalid_format"
            errors.append(
                f"{jp}: extracted_text_sha256 must be exactly 64 lowercase hexadecimal characters."
            )
        elif expected_sha256 != computed_sha256:
            ti_status = "mismatch"
            errors.append(
                f"{jp}: extracted_text_sha256 mismatch (expected {expected_sha256}, computed {computed_sha256})."
            )
        else:
            ti_status = "matched"

        text_integrity.append({
            "path": jp,
            "extracted_text_path": ext_path,
            "computed_sha256": computed_sha256,
            "expected_sha256": expected_sha256,
            "status": ti_status,
        })

        questions = data["questions"]
        if not isinstance(questions, list):
            errors.append(f"{jp}: 'questions' must be a list")
            continue

        for idx, q in enumerate(questions):
            q_loc = f"{jp}:questions[{idx}]"
            if not isinstance(q, dict):
                errors.append(f"{q_loc}: must be an object")
                continue

            missing_q = REQUIRED_QUESTION_KEYS - set(q.keys())
            if missing_q:
                errors.append(f"{q_loc}: missing keys {sorted(missing_q)}")
                continue

            qid = q["id"]
            if qid in seen_qids:
                errors.append(f"{q_loc}: duplicate question id '{qid}'")
            seen_qids.add(qid)
            total_questions += 1

            if "annotator_notes" in q and not isinstance(q["annotator_notes"], str):
                errors.append(f"{q_loc} ({qid}): 'annotator_notes' must be a string")

            qtype = q["type"]
            if qtype not in ALLOWED_TYPES:
                errors.append(f"{q_loc} ({qid}): invalid type '{qtype}'")
            else:
                type_counts[qtype] += 1

            answerable = q["answerable"]
            if not isinstance(answerable, bool):
                errors.append(f"{q_loc} ({qid}): 'answerable' must be boolean")
                continue

            if qtype == "unanswerable" and answerable:
                errors.append(f"{q_loc} ({qid}): type='unanswerable' requires answerable=false")
            if not answerable and qtype != "unanswerable":
                errors.append(f"{q_loc} ({qid}): answerable=false requires type='unanswerable'")

            if not answerable:
                if q["gold_direct"] or q["gold_supporting"]:
                    errors.append(f"{q_loc} ({qid}): answerable=false must have empty gold_direct and gold_supporting")
            else:
                if not q["gold_direct"]:
                    errors.append(f"{q_loc} ({qid}): answerable=true requires at least one gold_direct quote")

            valid_spans: dict[str, list[dict]] = {"gold_direct": [], "gold_supporting": []}
            for field in ("gold_direct", "gold_supporting"):
                spans = q[field]
                if not isinstance(spans, list):
                    errors.append(f"{q_loc} ({qid}).{field}: must be a list")
                    continue
                for s_idx, sp in enumerate(spans):
                    if not isinstance(sp, dict) or not {"quote", "start", "end"}.issubset(sp.keys()):
                        errors.append(f"{q_loc} ({qid}).{field}[{s_idx}]: must have quote, start, end")
                        continue
                    quote, start, end = sp["quote"], sp["start"], sp["end"]
                    if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start or end > len(ext_text):
                        errors.append(f"{q_loc} ({qid}).{field}[{s_idx}]: invalid offsets [{start}:{end}] for text len {len(ext_text)}")
                        continue
                    actual = ext_text[start:end]
                    if actual != quote:
                        errors.append(f"{q_loc} ({qid}).{field}[{s_idx}]: text[{start}:{end}] does not match quote exactly")
                        continue
                    if not quote.strip():
                        errors.append(f"{q_loc} ({qid}).{field}[{s_idx}]: quote must not be empty or whitespace-only")
                        continue
                    if any(not (end <= hs or start >= he) for hs, he in header_spans):
                        errors.append(
                            f"{q_loc} ({qid}).{field}[{s_idx}]: span [{start}:{end}] overlaps structural section/page header"
                        )
                        continue
                    if any(not (end <= ss or start >= se) for ss, se in separator_spans):
                        errors.append(
                            f"{q_loc} ({qid}).{field}[{s_idx}]: span [{start}:{end}] overlaps inter-block separator"
                        )
                        continue
                    valid_spans[field].append({"start": start, "end": end, "index": s_idx})

            for msg in check_span_overlaps(valid_spans["gold_direct"], valid_spans["gold_supporting"]):
                errors.append(f"{q_loc} ({qid}): {msg}")

            try:
                ann_dt = datetime.fromisoformat(q["annotated_at"])
                if ann_dt.tzinfo is None:
                    errors.append(f"{q_loc} ({qid}): annotated_at must include timezone offset")
                else:
                    for rf in relevant_retrieval_files:
                        rf_path, rf_mtime = rf["path"], rf["mtime"]
                        if ann_dt.astimezone(timezone.utc) >= rf_mtime:
                            errors.append(
                                f"{q_loc} ({qid}): annotated_at ({q['annotated_at']}) does not precede retrieval output '{rf_path}' ({rf_mtime.isoformat()})"
                            )
            except ValueError as exc:
                errors.append(f"{q_loc} ({qid}): invalid annotated_at ISO timestamp ({exc})")

    min_papers = PILOT_MIN_PAPERS if pilot else MIN_PAPERS
    min_questions = PILOT_MIN_TOTAL_QUESTIONS if pilot else MIN_TOTAL_QUESTIONS

    if len(seen_papers) < min_papers:
        errors.append(f"Corpus check: {len(seen_papers)} papers < minimum {min_papers}")
    if total_questions < min_questions:
        errors.append(f"Corpus check: {total_questions} questions < minimum {min_questions}")
    if type_counts["unanswerable"] < MIN_UNANSWERABLE:
        errors.append(f"Corpus check: {type_counts['unanswerable']} unanswerable < minimum {MIN_UNANSWERABLE}")

    summary = {
        "mode": "pilot" if pilot else "full",
        "papers": len(seen_papers),
        "total_questions": total_questions,
        "type_counts": type_counts,
        "retrieval_outputs_checked": [rf["path"] for rf in retrieval_files],
        "warnings": warnings,
        "git_audit": git_audit,
        "text_integrity": text_integrity,
    }
    return errors, summary


def main():
    parser = argparse.ArgumentParser(description="Validate Synapse benchmark annotation JSON files.")
    parser.add_argument("paths", nargs="*", help="Paper JSON files (defaults to benchmark/papers/*.json)")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Validate a pilot benchmark (relaxes paper/question minimums to 2/16 while keeping 4 unanswerable).",
    )
    args = parser.parse_args()

    paths = args.paths or sorted(glob.glob("benchmark/papers/*.json"))
    if not paths:
        print("No benchmark JSON files found (pass paths or create benchmark/papers/*.json).", file=sys.stderr)
        sys.exit(2)

    errors, summary = validate_files(paths, pilot=args.pilot)
    print("Summary:", json.dumps(summary, indent=2))
    if errors:
        print(f"\nFAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)
    print("\nPASSED: All annotations valid.")


if __name__ == "__main__":
    main()
