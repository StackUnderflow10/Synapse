import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from benchmark.annotate_helper import cmd_extract, cmd_find, cmd_show, extract_pipeline_text
from benchmark.text_integrity import (
    compute_canonical_sha256,
    read_canonical_text,
    write_canonical_text,
)
from benchmark.validate import check_span_overlaps, find_structural_spans, validate_files, main as validate_main


class TestBenchmarkValidate(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        self.sample_text = (
            "Section: abstract | Page: 1\n"
            "We propose SparseAttention for long-context modeling.\n\n"
            "Section: methods | Page: 2\n"
            "The model uses block-sparse kernels with window size 128 and achieves 29.5 BLEU."
        )

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _make_question(
        self,
        qid: str,
        qtype: str = "definition",
        answerable: bool = True,
        quote: str = "We propose SparseAttention for long-context modeling.",
        annotated_at: str = "2026-11-30T10:00:00+00:00",
    ) -> dict:
        if answerable:
            start = self.sample_text.index(quote)
            end = start + len(quote)
            gold_direct = [{"quote": quote, "start": start, "end": end}]
        else:
            gold_direct = []
        return {
            "id": qid,
            "question": f"Sample question {qid}?",
            "type": qtype,
            "gold_direct": gold_direct,
            "gold_supporting": [],
            "expected_answer": "Sample answer." if answerable else "Not stated in paper.",
            "answerable": answerable,
            "annotated_at": annotated_at,
            "annotator_notes": "",
        }

    def _write_paper(
        self,
        paper_id: str,
        questions: list[dict],
        ext_rel_path: str | None = None,
        write_ext: bool = True,
    ) -> str:
        if ext_rel_path is None:
            ext_rel_path = f"benchmark/extracted/{paper_id}.txt"
        if write_ext:
            os.makedirs(os.path.dirname(ext_rel_path), exist_ok=True)
            with open(ext_rel_path, "w", encoding="utf-8") as f:
                f.write(self.sample_text)
        paper_path = f"benchmark/papers/{paper_id}.json"
        payload = {
            "paper_id": paper_id,
            "arxiv_id": paper_id,
            "extracted_text_path": ext_rel_path,
            "extracted_text_sha256": compute_canonical_sha256(self.sample_text),
            "questions": questions,
        }
        with open(paper_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return paper_path

    def _build_pilot_fixture(self) -> list[str]:
        p1_qs = [
            self._make_question("2401.00001_q01"),
            self._make_question("2401.00001_q02"),
            self._make_question("2401.00001_q03"),
            self._make_question("2401.00001_q04"),
            self._make_question("2401.00001_q05"),
            self._make_question("2401.00001_q06"),
            self._make_question("2401.00001_q07", qtype="unanswerable", answerable=False),
            self._make_question("2401.00001_q08", qtype="unanswerable", answerable=False),
        ]
        p2_qs = [
            self._make_question("2401.00002_q01"),
            self._make_question("2401.00002_q02"),
            self._make_question("2401.00002_q03"),
            self._make_question("2401.00002_q04"),
            self._make_question("2401.00002_q05"),
            self._make_question("2401.00002_q06"),
            self._make_question("2401.00002_q07", qtype="unanswerable", answerable=False),
            self._make_question("2401.00002_q08", qtype="unanswerable", answerable=False),
        ]
        return [
            self._write_paper("2401.00001", p1_qs),
            self._write_paper("2401.00002", p2_qs),
        ]

    # A. Full mode rejects an otherwise valid 2-paper, 16-question, 4-unanswerable fixture.
    def test_full_mode_rejects_pilot_fixture(self):
        paths = self._build_pilot_fixture()
        errors, summary = validate_files(paths, pilot=False)
        self.assertEqual(summary["mode"], "full")
        self.assertTrue(any("2 papers < minimum 5" in e for e in errors))
        self.assertTrue(any("16 questions < minimum 40" in e for e in errors))

    # B. Pilot mode accepts the same fixture and reports mode="pilot".
    def test_pilot_mode_accepts_pilot_fixture(self):
        paths = self._build_pilot_fixture()
        errors, summary = validate_files(paths, pilot=True)
        self.assertEqual(errors, [])
        self.assertEqual(summary["mode"], "pilot")
        self.assertEqual(summary["papers"], 2)
        self.assertEqual(summary["total_questions"], 16)
        self.assertEqual(summary["type_counts"]["unanswerable"], 4)

    # C. Full mode continues to enforce 5 papers, 40 questions, and 4 unanswerable questions.
    def test_full_mode_accepts_5_papers_40_questions_4_unanswerable(self):
        paths = []
        unans_remaining = 4
        for p_idx in range(1, 6):
            pid = f"2401.0000{p_idx}"
            qs = []
            for q_idx in range(1, 9):
                if unans_remaining > 0 and q_idx == 8:
                    qs.append(self._make_question(f"{pid}_q{q_idx:02d}", qtype="unanswerable", answerable=False))
                    unans_remaining -= 1
                else:
                    qs.append(self._make_question(f"{pid}_q{q_idx:02d}"))
            paths.append(self._write_paper(pid, qs))

        errors, summary = validate_files(paths)
        self.assertEqual(errors, [])
        self.assertEqual(summary["mode"], "full")
        self.assertEqual(summary["papers"], 5)
        self.assertEqual(summary["total_questions"], 40)
        self.assertEqual(summary["type_counts"]["unanswerable"], 4)

    # D. Pilot mode rejects <2 papers, <16 questions, and <4 unanswerable.
    def test_pilot_mode_rejects_insufficient_counts(self):
        # 1 paper, 16 questions, 4 unanswerable
        qs_16 = [
            self._make_question(f"p1_q{i:02d}", qtype="unanswerable" if i > 12 else "definition", answerable=(i <= 12))
            for i in range(1, 17)
        ]
        p1 = self._write_paper("2401.00001", qs_16)
        errors, _ = validate_files([p1], pilot=True)
        self.assertTrue(any("1 papers < minimum 2" in e for e in errors))

        # 2 papers, 15 questions, 4 unanswerable
        p1_8 = [self._make_question(f"p1_q{i}", qtype="unanswerable" if i > 6 else "definition", answerable=(i <= 6)) for i in range(1, 9)]
        p2_7 = [self._make_question(f"p2_q{i}", qtype="unanswerable" if i > 5 else "definition", answerable=(i <= 5)) for i in range(1, 8)]
        errors, _ = validate_files(
            [self._write_paper("2401.00001", p1_8), self._write_paper("2401.00002", p2_7)],
            pilot=True,
        )
        self.assertTrue(any("15 questions < minimum 16" in e for e in errors))

        # 2 papers, 16 questions, only 3 unanswerable
        p2_8_one_unans = [self._make_question(f"p2_q{i}", qtype="unanswerable" if i == 8 else "definition", answerable=(i != 8)) for i in range(1, 9)]
        errors, _ = validate_files(
            [self._write_paper("2401.00001", p1_8), self._write_paper("2401.00002", p2_8_one_unans)],
            pilot=True,
        )
        self.assertTrue(any("3 unanswerable < minimum 4" in e for e in errors))

    # E. Pilot mode still enforces all integrity checks.
    def test_pilot_mode_enforces_integrity_checks(self):
        paths = self._build_pilot_fixture()
        with open(paths[0], encoding="utf-8") as f:
            p1_data = json.load(f)

        # 1) Bad quote / offset mismatch
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][0]["gold_direct"][0]["start"] += 1
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("does not match quote exactly" in e for e in errors))

        # 2) answerable=false with non-empty gold
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][6]["gold_supporting"] = [bad["questions"][0]["gold_direct"][0]]
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("must have empty gold_direct and gold_supporting" in e for e in errors))

        # 3) Dev paper 1706.03762 excluded
        bad = json.loads(json.dumps(p1_data))
        bad["paper_id"] = "1706.03762"
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("1706.03762" in e for e in errors))

        # 4) Forbidden retrieval key
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][0]["retrieved_passages"] = []
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("forbidden retrieval-output key 'retrieved_passages'" in e for e in errors))

        # 5) Missing extracted text file
        bad = json.loads(json.dumps(p1_data))
        bad["extracted_text_path"] = "benchmark/extracted/does_not_exist.txt"
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("does not exist" in e for e in errors))

        # 6) Duplicate question IDs
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][1]["id"] = bad["questions"][0]["id"]
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("duplicate question id" in e for e in errors))

        # 7) Invalid question type
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][0]["type"] = "opinion"
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("invalid type 'opinion'" in e for e in errors))

        # 8) Invalid annotated_at (missing timezone)
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][0]["annotated_at"] = "2026-11-30T10:00:00"
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("must include timezone offset" in e for e in errors))

        # 9) Annotation timestamp not earlier than retrieval output
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(p1_data, f)
        os.makedirs("benchmark/outputs", exist_ok=True)
        ret_path = "benchmark/outputs/retrieval_run.json"
        with open(ret_path, "w", encoding="utf-8") as f:
            json.dump({
                "run_metadata": {"paper_json_paths": [paths[0], paths[1]]},
                "gold_chunk_mappings": [
                    {"id": p1_data["questions"][0]["id"], "paper_id": p1_data["paper_id"], "answerable": True, "mapped_spans": []},
                ],
            }, f)
        old_ts = (datetime.now(timezone.utc) - timedelta(days=1)).timestamp()
        os.utime(ret_path, (old_ts, old_ts))
        future_ts = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        bad = json.loads(json.dumps(p1_data))
        bad["questions"][0]["annotated_at"] = future_ts
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(bad, f)
        errors, _ = validate_files(paths, pilot=True)
        self.assertTrue(any("does not precede retrieval output" in e for e in errors))

    # F. CLI tests: --pilot, default full mode, and explicit positional paths.
    def test_cli_modes_and_positional_paths(self):
        paths = self._build_pilot_fixture()

        # Default invocation remains full mode -> exits with code 1 on pilot fixture.
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["benchmark.validate"]):
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                with self.assertRaises(SystemExit) as cm:
                    validate_main()
        self.assertEqual(cm.exception.code, 1)
        self.assertIn('"mode": "full"', buf_out.getvalue())

        # --pilot activates pilot mode -> passes cleanly.
        buf_out = io.StringIO()
        with mock.patch.object(sys, "argv", ["benchmark.validate", "--pilot"]):
            with contextlib.redirect_stdout(buf_out):
                validate_main()
        self.assertIn('"mode": "pilot"', buf_out.getvalue())
        self.assertIn("PASSED: All annotations valid.", buf_out.getvalue())

        # Explicit positional paths with --pilot work.
        buf_out = io.StringIO()
        with mock.patch.object(sys, "argv", ["benchmark.validate", "--pilot", paths[0], paths[1]]):
            with contextlib.redirect_stdout(buf_out):
                validate_main()
        self.assertIn('"mode": "pilot"', buf_out.getvalue())
        self.assertIn("PASSED: All annotations valid.", buf_out.getvalue())


class TestBenchmarkGitAudit(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        self.sample_text = (
            "Section: abstract | Page: 1\n"
            "We propose SparseAttention for long-context modeling.\n\n"
            "Section: methods | Page: 2\n"
            "The model uses block-sparse kernels with window size 128."
        )

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _init_git(self):
        subprocess.run(["git", "init"], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test Annotator"], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "annotator@example.com"], cwd=self.root, check=True, capture_output=True)

    def _commit(self, rel_paths: list[str], message: str, iso_date: str):
        subprocess.run(["git", "add", "--", *rel_paths], cwd=self.root, check=True, capture_output=True)
        env = os.environ.copy()
        env["GIT_AUTHOR_DATE"] = iso_date
        env["GIT_COMMITTER_DATE"] = iso_date
        subprocess.run(["git", "commit", "-m", message], cwd=self.root, env=env, check=True, capture_output=True)

    def _make_q(self, qid: str, answerable: bool = True, annotated_at: str = "2026-11-01T10:00:00+00:00") -> dict:
        quote = "We propose SparseAttention for long-context modeling."
        s = self.sample_text.index(quote)
        return {
            "id": qid,
            "question": f"Question {qid}?",
            "type": "definition" if answerable else "unanswerable",
            "gold_direct": [{"quote": quote, "start": s, "end": s + len(quote)}] if answerable else [],
            "gold_supporting": [],
            "expected_answer": "Ans." if answerable else "Not stated.",
            "answerable": answerable,
            "annotated_at": annotated_at,
            "annotator_notes": "",
        }

    def _write_paper(self, paper_id: str, n_qs: int, n_unans: int, annotated_at: str = "2026-11-01T10:00:00+00:00") -> tuple[str, str]:
        ext_rel = f"benchmark/extracted/{paper_id}.txt"
        with open(ext_rel, "w", encoding="utf-8") as f:
            f.write(self.sample_text)
        qs = [
            self._make_q(f"{paper_id}_q{i:02d}", answerable=(i > n_unans), annotated_at=annotated_at)
            for i in range(1, n_qs + 1)
        ]
        p_rel = f"benchmark/papers/{paper_id}.json"
        with open(p_rel, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "paper_id": paper_id,
                    "arxiv_id": paper_id,
                    "extracted_text_path": ext_rel,
                    "extracted_text_sha256": compute_canonical_sha256(self.sample_text),
                    "questions": qs,
                },
                f,
            )
        return p_rel, ext_rel

    def _write_retrieval_output(self, iso_date: str, paper_ids: list[str] | None = None) -> str:
        os.makedirs("benchmark/outputs", exist_ok=True)
        rp = "benchmark/outputs/retrieval_run.json"
        pids = paper_ids if paper_ids is not None else [f"2402.0000{i}" for i in range(1, 6)]
        with open(rp, "w", encoding="utf-8") as f:
            json.dump({
                "run_metadata": {"paper_json_paths": [f"benchmark/papers/{pid}.json" for pid in pids]},
                "gold_chunk_mappings": [
                    {"id": f"{pid}_q01", "paper_id": pid, "answerable": True, "mapped_spans": []}
                    for pid in pids
                ],
            }, f)
        ts = datetime.fromisoformat(iso_date).timestamp()
        os.utime(rp, (ts, ts))
        return rp

    def _build_full_5_papers(self) -> tuple[list[str], list[str]]:
        papers, exts = [], []
        for idx in range(1, 6):
            p, e = self._write_paper(f"2402.0000{idx}", n_qs=8, n_unans=(1 if idx <= 4 else 0))
            papers.append(p)
            exts.append(e)
        return papers, exts

    def _build_pilot_2_papers(self) -> tuple[list[str], list[str]]:
        p1, e1 = self._write_paper("2402.00001", n_qs=8, n_unans=2)
        p2, e2 = self._write_paper("2402.00002", n_qs=8, n_unans=2)
        return [p1, p2], [e1, e2]

    # 1. Tracked, clean annotation committed before retrieval outputs passes full mode.
    def test_tracked_clean_before_retrieval_passes_full_mode(self):
        self._init_git()
        papers, exts = self._build_full_5_papers()
        self._commit(papers + exts, "Initial benchmark annotations", "2026-11-10T10:00:00+00:00")
        self._write_retrieval_output("2026-11-15T10:00:00+00:00")

        errors, summary = validate_files(papers, pilot=False)
        self.assertEqual(errors, [])
        self.assertEqual(summary["warnings"], [])
        self.assertEqual(len(summary["git_audit"]), 5)
        self.assertTrue(all(g["tracked"] and g["clean"] and g["commit_count"] == 1 for g in summary["git_audit"]))

    # 2. Untracked annotation warns in pilot mode.
    def test_untracked_warns_in_pilot_mode(self):
        self._init_git()
        papers, _ = self._build_pilot_2_papers()
        errors, summary = validate_files(papers, pilot=True)
        self.assertEqual(errors, [])
        self.assertEqual(len(summary["warnings"]), 2)
        self.assertTrue(all(not g["tracked"] for g in summary["git_audit"]))

    # 3. Dirty annotation warns in pilot mode.
    def test_dirty_warns_in_pilot_mode(self):
        self._init_git()
        papers, exts = self._build_pilot_2_papers()
        self._commit(papers + exts, "Commit pilot", "2026-11-10T10:00:00+00:00")
        with open(papers[0], "a", encoding="utf-8") as f:
            f.write("\n")
        errors, summary = validate_files(papers, pilot=True)
        self.assertEqual(errors, [])
        self.assertEqual(len(summary["warnings"]), 1)
        self.assertTrue(summary["git_audit"][0]["tracked"])
        self.assertFalse(summary["git_audit"][0]["clean"])

    # 4 & 5. Untracked and dirty annotations fail full mode when retrieval outputs exist.
    def test_untracked_and_dirty_fail_full_mode_with_retrieval(self):
        self._init_git()
        papers, exts = self._build_full_5_papers()
        self._commit(papers[1:] + exts, "Commit 4 of 5", "2026-11-10T10:00:00+00:00")
        self._write_retrieval_output("2026-11-15T10:00:00+00:00")

        # papers[0] is untracked
        errors, _ = validate_files(papers, pilot=False)
        self.assertTrue(any("tracked in Git" in e for e in errors))

        # Commit papers[0], then make it dirty
        self._commit([papers[0]], "Commit 5th", "2026-11-10T11:00:00+00:00")
        with open(papers[0], "a", encoding="utf-8") as f:
            f.write("\n")
        errors, _ = validate_files(papers, pilot=False)
        self.assertTrue(any("clean (no uncommitted changes)" in e for e in errors))

    # 6. Latest commit after retrieval-output creation fails, even when annotated_at is backdated.
    def test_latest_commit_after_retrieval_fails_even_if_annotated_at_backdated(self):
        self._init_git()
        papers, exts = self._build_full_5_papers()
        self._commit(papers + exts, "Initial", "2026-11-10T10:00:00+00:00")
        self._write_retrieval_output("2026-11-15T10:00:00+00:00")

        # Edit papers[0] with backdated annotated_at and commit AFTER retrieval output
        with open(papers[0], encoding="utf-8") as f:
            d = json.load(f)
        d["questions"][0]["annotator_notes"] = "post-hoc tweak"
        d["questions"][0]["annotated_at"] = "2026-11-01T10:00:00+00:00"
        with open(papers[0], "w", encoding="utf-8") as f:
            json.dump(d, f)
        self._commit([papers[0]], "Post-retrieval edit", "2026-11-20T10:00:00+00:00")

        errors, summary = validate_files(papers, pilot=False)
        self.assertTrue(any("latest Git commit" in e and "does not precede retrieval output" in e for e in errors))
        self.assertEqual(summary["git_audit"][0]["commit_count"], 2)

    # 7. Multiple commits before retrieval are allowed.
    def test_multiple_commits_before_retrieval_allowed(self):
        self._init_git()
        papers, exts = self._build_full_5_papers()
        self._commit(papers + exts, "Draft 1", "2026-11-10T10:00:00+00:00")
        with open(papers[0], encoding="utf-8") as f:
            d = json.load(f)
        d["questions"][0]["annotator_notes"] = "refined before retrieval"
        with open(papers[0], "w", encoding="utf-8") as f:
            json.dump(d, f)
        self._commit([papers[0]], "Draft 2", "2026-11-12T10:00:00+00:00")
        self._write_retrieval_output("2026-11-15T10:00:00+00:00")

        errors, summary = validate_files(papers, pilot=False)
        self.assertEqual(errors, [])
        self.assertEqual(summary["git_audit"][0]["commit_count"], 2)

    # 8. Git unavailable or non-Git directory does not crash.
    def test_non_git_dir_and_missing_git_binary_do_not_crash(self):
        papers, _ = self._build_pilot_2_papers()
        # Non-Git directory
        errors, summary = validate_files(papers, pilot=True)
        self.assertEqual(errors, [])
        self.assertEqual(len(summary["warnings"]), 2)
        self.assertIsNone(summary["git_audit"][0]["clean"])

        # Missing git binary
        with mock.patch("benchmark.validate.subprocess.run", side_effect=FileNotFoundError("no git")):
            errors, summary = validate_files(papers, pilot=True)
            self.assertEqual(errors, [])
            self.assertEqual(len(summary["warnings"]), 2)

    # 9. Pilot and full modes retain existing integrity behavior (e.g. offset mismatch in clean Git repo).
    def test_integrity_checks_retained_with_git(self):
        self._init_git()
        papers, exts = self._build_pilot_2_papers()
        with open(papers[0], encoding="utf-8") as f:
            d = json.load(f)
        d["questions"][4]["gold_direct"][0]["start"] += 1
        with open(papers[0], "w", encoding="utf-8") as f:
            json.dump(d, f)
        self._commit(papers + exts, "Broken offset", "2026-11-10T10:00:00+00:00")

        errors, _ = validate_files(papers, pilot=True)
        self.assertTrue(any("does not match quote exactly" in e for e in errors))

    # 10. Files outside the repository are handled safely.
    def test_file_outside_repository_handled_safely(self):
        self._init_git()
        with tempfile.TemporaryDirectory() as outside_dir:
            ext_out = os.path.join(outside_dir, "ext.txt")
            with open(ext_out, "w", encoding="utf-8") as f:
                f.write(self.sample_text)
            qs1 = [self._make_q(f"out_q{i:02d}", answerable=(i > 2)) for i in range(1, 9)]
            p_out = os.path.join(outside_dir, "out.json")
            with open(p_out, "w", encoding="utf-8") as f:
                json.dump({"paper_id": "2402.00099", "arxiv_id": "2402.00099", "extracted_text_path": ext_out, "questions": qs1}, f)

            p2, e2 = self._write_paper("2402.00002", n_qs=8, n_unans=2)
            self._commit([p2, e2], "Inside repo", "2026-11-10T10:00:00+00:00")

            # Pilot warns safely
            errors, summary = validate_files([p_out, p2], pilot=True)
            self.assertEqual(errors, [])
            self.assertTrue(any("outside Git repository" in w for w in summary["warnings"]))

            # Full mode with retrieval output fails cleanly without crashing
            self._write_retrieval_output("2026-11-15T10:00:00+00:00", paper_ids=["2402.00099", "2402.00002"])
            errors, _ = validate_files([p_out, p2], pilot=False)
            self.assertTrue(any("outside Git repository" in e for e in errors))


class TestBenchmarkTextIntegrity(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        self.sample_text = (
            "Section: abstract | Page: 1\n"
            "We propose SparseAttention for long-context modeling.\n\n"
            "Section: methods | Page: 2\n"
            "The model uses block-sparse kernels with window size 128."
        )

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _make_q(self, qid: str, answerable: bool = True) -> dict:
        quote = "We propose SparseAttention for long-context modeling."
        s = self.sample_text.index(quote)
        return {
            "id": qid,
            "question": f"Question {qid}?",
            "type": "definition" if answerable else "unanswerable",
            "gold_direct": [{"quote": quote, "start": s, "end": s + len(quote)}] if answerable else [],
            "gold_supporting": [],
            "expected_answer": "Ans." if answerable else "Not stated.",
            "answerable": answerable,
            "annotated_at": "2026-11-01T10:00:00+00:00",
            "annotator_notes": "",
        }

    def _write_paper(
        self,
        paper_id: str,
        n_qs: int,
        n_unans: int,
        raw_bytes: bytes | None = None,
        sha_override: str | None = "__AUTO__",
    ) -> str:
        ext_rel = f"benchmark/extracted/{paper_id}.txt"
        if raw_bytes is not None:
            with open(ext_rel, "wb") as f:
                f.write(raw_bytes)
        else:
            write_canonical_text(ext_rel, self.sample_text)

        qs = [self._make_q(f"{paper_id}_q{i:02d}", answerable=(i > n_unans)) for i in range(1, n_qs + 1)]
        payload = {
            "paper_id": paper_id,
            "arxiv_id": paper_id,
            "extracted_text_path": ext_rel,
            "questions": qs,
        }
        if sha_override == "__AUTO__":
            payload["extracted_text_sha256"] = compute_canonical_sha256(self.sample_text)
        elif sha_override is not None:
            payload["extracted_text_sha256"] = sha_override

        p_rel = f"benchmark/papers/{paper_id}.json"
        with open(p_rel, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return p_rel

    def _build_pilot(self, **kwargs) -> list[str]:
        return [
            self._write_paper("2403.00001", 8, 2, **kwargs),
            self._write_paper("2403.00002", 8, 2),
        ]

    def _build_full(self, **kwargs) -> list[str]:
        return [
            self._write_paper(f"2403.0000{i}", 8, 1 if i <= 4 else 0, **(kwargs if i == 1 else {}))
            for i in range(1, 6)
        ]

    # 1. Correct hash passes in pilot and full modes.
    def test_correct_hash_passes_pilot_and_full(self):
        errors_p, sum_p = validate_files(self._build_pilot(), pilot=True)
        self.assertEqual(errors_p, [])
        self.assertTrue(all(t["status"] == "matched" for t in sum_p["text_integrity"]))

        errors_f, sum_f = validate_files(self._build_full(), pilot=False)
        self.assertEqual(errors_f, [])
        self.assertTrue(all(t["status"] == "matched" for t in sum_f["text_integrity"]))

    # 2 & 3. Missing hash warns in pilot mode and fails in full mode.
    def test_missing_hash_warns_in_pilot_fails_in_full(self):
        errors_p, sum_p = validate_files(self._build_pilot(sha_override=None), pilot=True)
        self.assertEqual(errors_p, [])
        self.assertTrue(any("missing extracted_text_sha256" in w for w in sum_p["warnings"]))
        self.assertEqual(sum_p["text_integrity"][0]["status"], "missing")

        errors_f, sum_f = validate_files(self._build_full(sha_override=None), pilot=False)
        self.assertTrue(any("missing required field 'extracted_text_sha256'" in e for e in errors_f))
        self.assertEqual(sum_f["text_integrity"][0]["status"], "missing")

    # 4. Invalid hash format fails in both modes.
    def test_invalid_hash_format_fails_both_modes(self):
        for bad_hash in ("not-a-hex-digest", "A" * 64, "0" * 63):
            errors_p, _ = validate_files(self._build_pilot(sha_override=bad_hash), pilot=True)
            self.assertTrue(any("64 lowercase hexadecimal" in e for e in errors_p))
            errors_f, _ = validate_files(self._build_full(sha_override=bad_hash), pilot=False)
            self.assertTrue(any("64 lowercase hexadecimal" in e for e in errors_f))

    # 5. Modified extracted text causes hash mismatch in both modes.
    def test_modified_extracted_text_mismatch_both_modes(self):
        modified_bytes = (self.sample_text + " ").encode("utf-8")
        errors_p, sum_p = validate_files(self._build_pilot(raw_bytes=modified_bytes), pilot=True)
        self.assertTrue(any("extracted_text_sha256 mismatch" in e for e in errors_p))
        self.assertEqual(sum_p["text_integrity"][0]["status"], "mismatch")

        errors_f, sum_f = validate_files(self._build_full(raw_bytes=modified_bytes), pilot=False)
        self.assertTrue(any("extracted_text_sha256 mismatch" in e for e in errors_f))
        self.assertEqual(sum_f["text_integrity"][0]["status"], "mismatch")

    # 6 & 7. LF and CRLF produce identical canonical hashes and identical character offsets.
    def test_lf_and_crlf_identical_hash_and_offsets(self):
        crlf_bytes = self.sample_text.replace("\n", "\r\n").encode("utf-8")
        lf_bytes = self.sample_text.encode("utf-8")
        self.assertNotEqual(crlf_bytes, lf_bytes)

        paths = [
            self._write_paper("2403.00001", 8, 2, raw_bytes=crlf_bytes),
            self._write_paper("2403.00002", 8, 2, raw_bytes=lf_bytes),
        ]
        errors, summary = validate_files(paths, pilot=True)
        self.assertEqual(errors, [])
        h1 = summary["text_integrity"][0]["computed_sha256"]
        h2 = summary["text_integrity"][1]["computed_sha256"]
        self.assertEqual(h1, h2)
        self.assertEqual(read_canonical_text("benchmark/extracted/2403.00001.txt"), read_canonical_text("benchmark/extracted/2403.00002.txt"))

    # 8 & 9. Headers, separators, whitespace, and punctuation all affect the hash.
    def test_headers_separators_whitespace_punctuation_affect_hash(self):
        base = compute_canonical_sha256(self.sample_text)
        diff_header = compute_canonical_sha256(self.sample_text.replace("Page: 1", "Page: 2"))
        diff_sep = compute_canonical_sha256(self.sample_text.replace("\n\n", "\n"))
        diff_ws = compute_canonical_sha256(self.sample_text.replace("long-context", "long- context"))
        diff_punct = compute_canonical_sha256(self.sample_text.replace("128.", "128"))
        self.assertEqual(len({base, diff_header, diff_sep, diff_ws, diff_punct}), 5)


class TestAnnotateHelperWorkflow(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _create_temp_pdf(self, pdf_path: str) -> None:
        import pymupdf

        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "1 Introduction", fontsize=14)
        p1.insert_text((72, 100), "We introduce TestModel for dense retrieval.", fontsize=11)
        p2 = doc.new_page()
        p2.insert_text((72, 72), "2 Methods", fontsize=14)
        p2.insert_text((72, 100), "TestModel uses 12 layers and achieves 42.1 BLEU.", fontsize=11)
        doc.save(pdf_path)
        doc.close()

    def test_cmd_extract_lf_only_and_hash_matches_validator(self):
        pdf_path = os.path.join(self.root, "2404.00001.pdf")
        out_path = "benchmark/extracted/2404.00001.txt"
        paper_json = "benchmark/papers/2404.00001.json"
        self._create_temp_pdf(pdf_path)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_extract(pdf_path, out_path, paper_json=paper_json)

        with open(out_path, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r\n", raw)
        self.assertNotIn(b"\r", raw)
        self.assertIn(b"\n", raw)

        with open(paper_json, encoding="utf-8") as f:
            pdata = json.load(f)
        self.assertEqual(pdata["extracted_text_path"], out_path)
        self.assertRegex(pdata["extracted_text_sha256"], r"^[0-9a-f]{64}$")

        # Validate hash independently via validate_files
        _, summary = validate_files([paper_json], pilot=True)
        self.assertEqual(summary["text_integrity"][0]["computed_sha256"], pdata["extracted_text_sha256"])
        self.assertEqual(summary["text_integrity"][0]["status"], "matched")

    def test_paper_json_preserves_existing_metadata_and_gold_annotations(self):
        pdf_path = os.path.join(self.root, "2404.00002.pdf")
        out_path = "benchmark/extracted/2404.00002.txt"
        paper_json = "benchmark/papers/2404.00002.json"
        self._create_temp_pdf(pdf_path)

        extracted = extract_pipeline_text(pdf_path)
        quote = "TestModel uses 12 layers and achieves 42.1 BLEU."
        start = extracted.index(quote)
        existing_payload = {
            "paper_id": "custom_paper_id",
            "arxiv_id": "2404.00002",
            "custom_note": "preserve me",
            "extracted_text_path": out_path,
            "questions": [
                {
                    "id": "custom_q01",
                    "question": "How many layers does TestModel use?",
                    "type": "numeric_fact",
                    "gold_direct": [{"quote": quote, "start": start, "end": start + len(quote)}],
                    "gold_supporting": [],
                    "expected_answer": "12 layers.",
                    "answerable": True,
                    "annotated_at": "2026-11-01T10:00:00+00:00",
                    "annotator_notes": "keep untouched",
                }
            ],
        }
        with open(paper_json, "w", encoding="utf-8") as f:
            json.dump(existing_payload, f)

        with contextlib.redirect_stdout(io.StringIO()):
            cmd_extract(pdf_path, out_path, paper_json=paper_json)

        with open(paper_json, encoding="utf-8") as f:
            updated = json.load(f)
        self.assertEqual(updated["paper_id"], "custom_paper_id")
        self.assertEqual(updated["custom_note"], "preserve me")
        self.assertEqual(updated["questions"], existing_payload["questions"])
        self.assertEqual(updated["extracted_text_sha256"], compute_canonical_sha256(extracted))

    def test_cmd_show_and_cmd_find_consistent_with_canonical_offsets(self):
        pdf_path = os.path.join(self.root, "2404.00003.pdf")
        out_path = "benchmark/extracted/2404.00003.txt"
        self._create_temp_pdf(pdf_path)

        with contextlib.redirect_stdout(io.StringIO()):
            cmd_extract(pdf_path, out_path)

        quote = "We introduce TestModel for dense retrieval."
        find_buf = io.StringIO()
        with contextlib.redirect_stdout(find_buf):
            cmd_find(out_path, quote)
        matches = json.loads(find_buf.getvalue())
        self.assertEqual(len(matches), 1)
        m = matches[0]
        canonical = read_canonical_text(out_path)
        self.assertEqual(canonical[m["start"]:m["end"]], quote)

        show_buf = io.StringIO()
        with contextlib.redirect_stdout(show_buf):
            cmd_show(out_path, 0, None)
        self.assertIn(f"[{m['start']}:", show_buf.getvalue())
        self.assertIn(quote, show_buf.getvalue())

    def test_write_canonical_text_preserves_internal_whitespace_and_punctuation(self):
        raw_text = "Section: abstract | Page: 1\r\nDouble  space, and trailing space.  \r\n"
        out_path = "benchmark/extracted/ws_check.txt"
        written = write_canonical_text(out_path, raw_text)
        self.assertEqual(written, "Section: abstract | Page: 1\nDouble  space, and trailing space.  \n")
        self.assertEqual(read_canonical_text(out_path), written)

    def test_paper_json_absent_path_populates_path_and_hash(self):
        pdf_path = os.path.join(self.root, "2404.00004.pdf")
        out_path = "benchmark/extracted/2404.00004.txt"
        paper_json = "benchmark/papers/2404.00004.json"
        self._create_temp_pdf(pdf_path)

        initial = {"paper_id": "2404.00004", "arxiv_id": "2404.00004", "questions": []}
        with open(paper_json, "w", encoding="utf-8") as f:
            json.dump(initial, f)

        with contextlib.redirect_stdout(io.StringIO()):
            cmd_extract(pdf_path, out_path, paper_json=paper_json)

        with open(paper_json, encoding="utf-8") as f:
            updated = json.load(f)
        self.assertEqual(updated["extracted_text_path"], out_path)
        self.assertEqual(updated["extracted_text_sha256"], compute_canonical_sha256(read_canonical_text(out_path)))

    def test_paper_json_mismatched_path_fails_without_modifying_json(self):
        pdf_path = os.path.join(self.root, "2404.00005.pdf")
        out_path = "benchmark/extracted/2404.00005_new.txt"
        paper_json = "benchmark/papers/2404.00005.json"
        self._create_temp_pdf(pdf_path)

        original_payload = {
            "paper_id": "2404.00005",
            "arxiv_id": "2404.00005",
            "extracted_text_path": "benchmark/extracted/2404.00005_old.txt",
            "extracted_text_sha256": "0" * 64,
            "questions": [
                {
                    "id": "q_keep",
                    "question": "Keep me?",
                    "type": "unanswerable",
                    "gold_direct": [],
                    "gold_supporting": [],
                    "expected_answer": "Not stated.",
                    "answerable": False,
                    "annotated_at": "2026-11-01T10:00:00+00:00",
                    "annotator_notes": "original",
                }
            ],
        }
        with open(paper_json, "w", encoding="utf-8") as f:
            json.dump(original_payload, f)
        with open(paper_json, "rb") as f:
            before_bytes = f.read()

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError) as ctx:
                cmd_extract(pdf_path, out_path, paper_json=paper_json)
        self.assertIn("differs from output path", str(ctx.exception))

        with open(paper_json, "rb") as f:
            after_bytes = f.read()
        self.assertEqual(before_bytes, after_bytes)

    @unittest.skipUnless(os.name == "nt", "Case-insensitive filesystem path comparison applies on Windows")
    def test_paper_json_path_differing_only_in_casing_matches_on_windows(self):
        pdf_path = os.path.join(self.root, "2404.00006.pdf")
        out_path = "benchmark/extracted/2404.00006.txt"
        cased_path = "Benchmark/Extracted/2404.00006.TXT"
        paper_json = "benchmark/papers/2404.00006.json"
        self._create_temp_pdf(pdf_path)

        initial = {
            "paper_id": "2404.00006",
            "arxiv_id": "2404.00006",
            "extracted_text_path": cased_path,
            "questions": [],
        }
        with open(paper_json, "w", encoding="utf-8") as f:
            json.dump(initial, f)

        with contextlib.redirect_stdout(io.StringIO()):
            cmd_extract(pdf_path, out_path, paper_json=paper_json)

        with open(paper_json, encoding="utf-8") as f:
            updated = json.load(f)
        self.assertEqual(updated["extracted_text_path"], cased_path)
        self.assertEqual(updated["extracted_text_sha256"], compute_canonical_sha256(read_canonical_text(out_path)))


class TestOptionalAnnotatorNotes(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        self.sample_text = (
            "Section: abstract | Page: 1\n"
            "We propose SparseAttention for long-context modeling."
        )

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _make_q(self, qid: str, answerable: bool = True, **extra) -> dict:
        quote = "We propose SparseAttention for long-context modeling."
        s = self.sample_text.index(quote)
        q = {
            "id": qid,
            "question": f"Question {qid}?",
            "type": "definition" if answerable else "unanswerable",
            "gold_direct": [{"quote": quote, "start": s, "end": s + len(quote)}] if answerable else [],
            "gold_supporting": [],
            "expected_answer": "Ans." if answerable else "Not stated.",
            "answerable": answerable,
            "annotated_at": "2026-11-01T10:00:00+00:00",
        }
        q.update(extra)
        return q

    def _write_papers(self, n_papers: int, q1_override: dict | None = None) -> list[str]:
        paths = []
        sha = compute_canonical_sha256(self.sample_text)
        unans_left = 4
        for p_idx in range(1, n_papers + 1):
            pid = f"2405.0000{p_idx}"
            ext_rel = f"benchmark/extracted/{pid}.txt"
            write_canonical_text(ext_rel, self.sample_text)
            qs = []
            for q_idx in range(1, 9):
                if p_idx == 1 and q_idx == 1 and q1_override is not None:
                    qs.append(q1_override)
                elif unans_left > 0 and q_idx >= 7:
                    qs.append(self._make_q(f"{pid}_q{q_idx:02d}", answerable=False))
                    unans_left -= 1
                else:
                    qs.append(self._make_q(f"{pid}_q{q_idx:02d}", answerable=True))
            p_rel = f"benchmark/papers/{pid}.json"
            with open(p_rel, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "paper_id": pid,
                        "arxiv_id": pid,
                        "extracted_text_path": ext_rel,
                        "extracted_text_sha256": sha,
                        "questions": qs,
                    },
                    f,
                )
            paths.append(p_rel)
        return paths

    def test_missing_annotator_notes_passes_pilot_and_full(self):
        errors_p, _ = validate_files(self._write_papers(2), pilot=True)
        self.assertEqual(errors_p, [])
        errors_f, _ = validate_files(self._write_papers(5), pilot=False)
        self.assertEqual(errors_f, [])

    def test_valid_annotator_notes_passes_pilot_and_full(self):
        q_note = self._make_q("2405.00001_q01", annotator_notes="Explicit definition in abstract.")
        self.assertEqual(validate_files(self._write_papers(2, q1_override=q_note), pilot=True)[0], [])
        self.assertEqual(validate_files(self._write_papers(5, q1_override=q_note), pilot=False)[0], [])

    def test_invalid_annotator_notes_type_rejected_in_pilot_and_full(self):
        for bad_val in (None, 123, ["note"], {"k": "v"}):
            q_bad = self._make_q("2405.00001_q01", annotator_notes=bad_val)
            errors_p, _ = validate_files(self._write_papers(2, q1_override=q_bad), pilot=True)
            self.assertTrue(any("'annotator_notes' must be a string" in e for e in errors_p))
            errors_f, _ = validate_files(self._write_papers(5, q1_override=q_bad), pilot=False)
            self.assertTrue(any("'annotator_notes' must be a string" in e for e in errors_f))

    def test_other_required_question_fields_still_enforced(self):
        q_missing = self._make_q("2405.00001_q01")
        del q_missing["expected_answer"]
        errors_p, _ = validate_files(self._write_papers(2, q1_override=q_missing), pilot=True)
        self.assertTrue(any("missing keys ['expected_answer']" in e for e in errors_p))
        errors_f, _ = validate_files(self._write_papers(5, q1_override=q_missing), pilot=False)
        self.assertTrue(any("missing keys ['expected_answer']" in e for e in errors_f))


class TestStructuralBoundaryValidation(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        self.doc_text = (
            "Section: introduction | Page: 1\n"
            "First paragraph introduces SparseAttention.\n\n"
            "Second paragraph notes: Section: 3.1 explains the kernel.\n\n"
            "Section: methods | Page: 2\n"
            "The model uses 12 layers."
        )

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _make_q(self, qid: str, quote: str | None = None, field: str = "gold_direct", answerable: bool = True) -> dict:
        if not answerable:
            gd, gs = [], []
        else:
            assert quote is not None
            s = self.doc_text.index(quote)
            span = {"quote": quote, "start": s, "end": s + len(quote)}
            if field == "gold_direct":
                gd, gs = [span], []
            else:
                prose = "The model uses 12 layers."
                ps = self.doc_text.index(prose)
                gd = [{"quote": prose, "start": ps, "end": ps + len(prose)}]
                gs = [span]
        return {
            "id": qid,
            "question": f"Question {qid}?",
            "type": "definition" if answerable else "unanswerable",
            "gold_direct": gd,
            "gold_supporting": gs,
            "expected_answer": "Ans." if answerable else "Not stated.",
            "answerable": answerable,
            "annotated_at": "2026-11-01T10:00:00+00:00",
        }

    def _write_pilot_with_q1(self, q1: dict, use_crlf: bool = False) -> list[str]:
        raw = (self.doc_text.replace("\n", "\r\n") if use_crlf else self.doc_text).encode("utf-8")
        sha = compute_canonical_sha256(self.doc_text)
        paths = []
        for pid_idx in (1, 2):
            pid = f"2406.0000{pid_idx}"
            ext_rel = f"benchmark/extracted/{pid}.txt"
            with open(ext_rel, "wb") as f:
                f.write(raw)
            qs = []
            for q_idx in range(1, 9):
                if pid_idx == 1 and q_idx == 1:
                    qs.append(q1)
                elif q_idx >= 7:
                    qs.append(self._make_q(f"{pid}_q{q_idx:02d}", answerable=False))
                else:
                    qs.append(self._make_q(f"{pid}_q{q_idx:02d}", quote="The model uses 12 layers."))
            p_rel = f"benchmark/papers/{pid}.json"
            with open(p_rel, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "paper_id": pid,
                        "arxiv_id": pid,
                        "extracted_text_path": ext_rel,
                        "extracted_text_sha256": sha,
                        "questions": qs,
                    },
                    f,
                )
            paths.append(p_rel)
        return paths

    # 5 & 6. Header/separator offsets exact; "Section:" in prose ignored.
    def test_structural_span_detection_and_prose_section_word(self):
        headers, seps = find_structural_spans(self.doc_text)
        self.assertEqual(len(headers), 2)
        self.assertEqual(self.doc_text[headers[0][0]:headers[0][1]], "Section: introduction | Page: 1\n")
        self.assertEqual(self.doc_text[headers[1][0]:headers[1][1]], "Section: methods | Page: 2\n")
        self.assertEqual(len(seps), 1)
        self.assertEqual(self.doc_text[seps[0][0]:seps[0][1]], "\n\n")
        self.assertEqual(seps[0][1], headers[1][0])

        # "Section: 3.1" inside prose passes
        q1 = self._make_q("2406.00001_q01", quote="Second paragraph notes: Section: 3.1 explains the kernel.")
        errors, _ = validate_files(self._write_pilot_with_q1(q1), pilot=True)
        self.assertEqual(errors, [])

    # 1, 4 & 7. Prose and intra-block paragraph break pass across LF and CRLF.
    def test_prose_and_intrablock_paragraph_pass_across_lf_and_crlf(self):
        para_quote = "First paragraph introduces SparseAttention.\n\nSecond paragraph notes: Section: 3.1 explains the kernel."
        q1 = self._make_q("2406.00001_q01", quote=para_quote)
        self.assertEqual(validate_files(self._write_pilot_with_q1(q1, use_crlf=False), pilot=True)[0], [])
        self.assertEqual(validate_files(self._write_pilot_with_q1(q1, use_crlf=True), pilot=True)[0], [])

    # 2, 3 & 8. Header overlap, inter-block separator span, and whitespace-only rejected in BOTH gold_direct and gold_supporting.
    def test_header_separator_and_empty_rejected_in_direct_and_supporting(self):
        header_overlap = "Page: 1\nFirst paragraph introduces SparseAttention."
        sep_cross = "Second paragraph notes: Section: 3.1 explains the kernel.\n\nSection: methods | Page: 2\nThe model"
        sep_only = "\n\n"

        for field in ("gold_direct", "gold_supporting"):
            q_hdr = self._make_q("2406.00001_q01", quote=header_overlap, field=field)
            errs_hdr, _ = validate_files(self._write_pilot_with_q1(q_hdr), pilot=True)
            self.assertTrue(any("overlaps structural section/page header" in e for e in errs_hdr))

            q_cross = self._make_q("2406.00001_q01", quote=sep_cross, field=field)
            errs_cross, _ = validate_files(self._write_pilot_with_q1(q_cross), pilot=True)
            self.assertTrue(any("overlaps structural section/page header" in e or "overlaps inter-block separator" in e for e in errs_cross))

            # Whitespace-only quote (inside prose double-newline)
            q_ws = self._make_q("2406.00001_q01", quote=sep_only, field=field)
            errs_ws, _ = validate_files(self._write_pilot_with_q1(q_ws), pilot=True)
            self.assertTrue(any("empty or whitespace-only" in e for e in errs_ws))


class TestSpanOverlapValidation(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = self._tmpdir.name
        os.chdir(self.root)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        self.doc_text = (
            "Section: methods | Page: 1\n"
            "First sentence defines SparseAttention, and second clause gives window 128. "
            "Second sentence explains scaling by 1/sqrt(dk). "
            "Third sentence states 42.1 BLEU."
        )

    def tearDown(self):
        os.chdir(self._orig_cwd)
        self._tmpdir.cleanup()

    def _span(self, sub: str) -> dict:
        s = self.doc_text.index(sub)
        return {"quote": sub, "start": s, "end": s + len(sub)}

    def _make_q(self, qid: str, direct: list[dict], supporting: list[dict], answerable: bool = True) -> dict:
        return {
            "id": qid,
            "question": f"Question {qid}?",
            "type": "definition" if answerable else "unanswerable",
            "gold_direct": direct,
            "gold_supporting": supporting,
            "expected_answer": "Ans." if answerable else "Not stated.",
            "answerable": answerable,
            "annotated_at": "2026-11-01T10:00:00+00:00",
        }

    def _write_pilot_with_q1(self, q1: dict, use_crlf: bool = False) -> list[str]:
        raw = (self.doc_text.replace("\n", "\r\n") if use_crlf else self.doc_text).encode("utf-8")
        sha = compute_canonical_sha256(self.doc_text)
        filler_span = self._span("Third sentence states 42.1 BLEU.")
        paths = []
        for pid_idx in (1, 2):
            pid = f"2407.0000{pid_idx}"
            ext_rel = f"benchmark/extracted/{pid}.txt"
            with open(ext_rel, "wb") as f:
                f.write(raw)
            qs = []
            for q_idx in range(1, 9):
                if pid_idx == 1 and q_idx == 1:
                    qs.append(q1)
                elif q_idx >= 7:
                    qs.append(self._make_q(f"{pid}_q{q_idx:02d}", [], [], answerable=False))
                else:
                    qs.append(self._make_q(f"{pid}_q{q_idx:02d}", [filler_span], []))
            p_rel = f"benchmark/papers/{pid}.json"
            with open(p_rel, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "paper_id": pid,
                        "arxiv_id": pid,
                        "extracted_text_path": ext_rel,
                        "extracted_text_sha256": sha,
                        "questions": qs,
                    },
                    f,
                )
            paths.append(p_rel)
        return paths

    # 1, 2, 3, 6. Cross-category exact duplicate, partial overlap, containment (both dirs), same-sentence overlap.
    def test_cross_category_overlaps_rejected(self):
        s2 = self._span("Second sentence explains scaling by 1/sqrt(dk).")
        # 1. Exact duplicate
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [s2], [s2])), pilot=True)
        self.assertTrue(any("cross-category exact duplicate" in e for e in errs))

        # 2. Partial cross-category overlap
        p1 = self._span("Second sentence explains scaling")
        p2 = self._span("explains scaling by 1/sqrt(dk).")
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [p1], [p2])), pilot=True)
        self.assertTrue(any("cross-category partial overlap" in e for e in errs))

        # 3a. Supporting contains direct
        outer = self._span("Second sentence explains scaling by 1/sqrt(dk). Third sentence states 42.1 BLEU.")
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [s2], [outer])), pilot=True)
        self.assertTrue(any("cross-category containment" in e for e in errs))

        # 3b. Direct contains supporting
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [outer], [s2])), pilot=True)
        self.assertTrue(any("cross-category containment" in e for e in errs))

        # 6. Same-sentence sub-clause overlap
        sub = self._span("defines SparseAttention")
        full_s1 = self._span("First sentence defines SparseAttention, and second clause gives window 128.")
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [sub], [full_s1])), pilot=True)
        self.assertTrue(any("cross-category containment" in e for e in errs))

    # 4, 5, 7, 12. Adjacent cross/intra-category, multi-sentence quotation, and LF/CRLF parity.
    def test_adjacent_and_multisource_allowed_across_lf_and_crlf(self):
        # 4. Adjacent cross-category (end_1 == start_2)
        part_a = self._span("First sentence defines SparseAttention, ")
        part_b = self._span("and second clause gives window 128.")
        self.assertEqual(part_a["end"], part_b["start"])
        q_adj_cross = self._make_q("q1", [part_b], [part_a])
        self.assertEqual(validate_files(self._write_pilot_with_q1(q_adj_cross, use_crlf=False), pilot=True)[0], [])
        self.assertEqual(validate_files(self._write_pilot_with_q1(q_adj_cross, use_crlf=True), pilot=True)[0], [])

        # 5. Adjacent intra-category
        q_adj_intra = self._make_q("q1", [part_a, part_b], [])
        self.assertEqual(validate_files(self._write_pilot_with_q1(q_adj_intra), pilot=True)[0], [])

        # 7. Single multi-sentence continuous quotation
        multi = self._span("Second sentence explains scaling by 1/sqrt(dk). Third sentence states 42.1 BLEU.")
        q_multi = self._make_q("q1", [multi], [])
        self.assertEqual(validate_files(self._write_pilot_with_q1(q_multi), pilot=True)[0], [])

    # 8, 9, 10. Intra-category duplicates and partial overlaps rejected.
    def test_intra_category_duplicates_and_partial_overlaps_rejected(self):
        s2 = self._span("Second sentence explains scaling by 1/sqrt(dk).")
        # 8. Duplicate in gold_direct
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [s2, s2], [])), pilot=True)
        self.assertTrue(any("intra-category exact duplicate within gold_direct" in e for e in errs))

        # 9. Duplicate in gold_supporting
        s3 = self._span("Third sentence states 42.1 BLEU.")
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [s3], [s2, s2])), pilot=True)
        self.assertTrue(any("intra-category exact duplicate within gold_supporting" in e for e in errs))

        # 10. Intra-category partial overlap
        p1 = self._span("Second sentence explains scaling")
        p2 = self._span("explains scaling by 1/sqrt(dk).")
        errs, _ = validate_files(self._write_pilot_with_q1(self._make_q("q1", [p1, p2], [])), pilot=True)
        self.assertTrue(any("intra-category partial overlap within gold_direct" in e for e in errs))

    # 11. Synthetic diagnostic: character-disjoint adjacent spans within one sentence pass validator
    #     but map to the same sentence unit under overlap-based sentence mapping.
    def test_diagnostic_adjacent_intrasentence_spans_collide_at_sentence_unit_level(self):
        full_sentence = self._span("First sentence defines SparseAttention, and second clause gives window 128.")
        left_half = self._span("First sentence defines SparseAttention, ")
        right_half = self._span("and second clause gives window 128.")
        self.assertEqual(left_half["end"], right_half["start"])
        self.assertEqual(check_span_overlaps([right_half], [left_half]), [])

        # Both character-disjoint spans overlap the same sentence interval [full_sentence.start, full_sentence.end)
        sent_start, sent_end = full_sentence["start"], full_sentence["end"]
        direct_hits_sentence = not (right_half["end"] <= sent_start or right_half["start"] >= sent_end)
        supporting_hits_sentence = not (left_half["end"] <= sent_start or left_half["start"] >= sent_end)
        self.assertTrue(direct_hits_sentence and supporting_hits_sentence)


class TestPaperSpecificTemporalValidation(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="synapse_paper_scope_")
        self.orig_cwd = os.getcwd()
        os.chdir(self.tmp_dir)
        os.makedirs("benchmark/papers", exist_ok=True)
        os.makedirs("benchmark/extracted", exist_ok=True)
        os.makedirs("benchmark/outputs", exist_ok=True)

    def tearDown(self):
        os.chdir(self.orig_cwd)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _init_git(self):
        subprocess.run(["git", "init"], cwd=self.tmp_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=self.tmp_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=self.tmp_dir, check=True, capture_output=True)

    def _commit(self, rel_paths: list[str], message: str, iso_date: str):
        subprocess.run(["git", "add", *rel_paths], cwd=self.tmp_dir, check=True, capture_output=True)
        env = os.environ.copy()
        env["GIT_AUTHOR_DATE"] = iso_date
        env["GIT_COMMITTER_DATE"] = iso_date
        subprocess.run(["git", "commit", "-m", message], cwd=self.tmp_dir, check=True, capture_output=True, env=env)

    def _write_paper(
        self,
        paper_id: str,
        annotated_at: str = "2026-12-05T14:34:00+05:30",
        n_qs: int = 8,
        n_unans: int = 2,
    ) -> str:
        ext_rel = f"benchmark/extracted/{paper_id}.txt"
        body = f"Section: introduction | Page: 1\n{paper_id} introduces a test method for benchmark validation."
        canonical = write_canonical_text(ext_rel, body)
        sha = compute_canonical_sha256(canonical)
        quote = f"{paper_id} introduces a test method for benchmark validation."
        start = canonical.index(quote)
        end = start + len(quote)

        questions = []
        for idx in range(1, n_qs + 1):
            is_unans = idx > (n_qs - n_unans)
            questions.append({
                "id": f"{paper_id}_q{idx:02d}",
                "question": f"Question {idx} for {paper_id}?",
                "type": "unanswerable" if is_unans else "definition",
                "gold_direct": [] if is_unans else [{"quote": quote, "start": start, "end": end}],
                "gold_supporting": [],
                "expected_answer": "Not stated." if is_unans else "A test method.",
                "answerable": not is_unans,
                "annotated_at": annotated_at,
            })

        p_rel = f"benchmark/papers/{paper_id}.json"
        with open(p_rel, "w", encoding="utf-8") as f:
            json.dump({
                "paper_id": paper_id,
                "arxiv_id": paper_id,
                "extracted_text_path": ext_rel,
                "extracted_text_sha256": sha,
                "questions": questions,
            }, f, indent=2)
        return p_rel

    def _write_scoped_result(
        self,
        rel_path: str,
        iso_date: str,
        paper_ids: list[str] | None = None,
        raw_payload: dict | str | None = None,
    ) -> str:
        os.makedirs(os.path.dirname(rel_path), exist_ok=True)
        with open(rel_path, "w", encoding="utf-8") as f:
            if isinstance(raw_payload, str):
                f.write(raw_payload)
            elif raw_payload is not None:
                json.dump(raw_payload, f)
            else:
                pids = paper_ids or []
                json.dump({
                    "run_metadata": {
                        "paper_json_paths": [f"benchmark/papers/{pid}.json" for pid in pids],
                    },
                    "gold_chunk_mappings": [
                        {"id": f"{pid}_q01", "paper_id": pid, "answerable": True, "mapped_spans": []}
                        for pid in pids
                    ],
                }, f)
        ts = datetime.fromisoformat(iso_date).timestamp()
        os.utime(rel_path, (ts, ts))
        return rel_path

    def test_unrelated_old_retrieval_output_does_not_fail_new_paper(self):
        self._init_git()
        p_old1 = self._write_paper("2305.13062", annotated_at="2026-12-01T10:00:00+00:00")
        p_old2 = self._write_paper("2402.02998", annotated_at="2026-12-01T10:00:00+00:00")
        self._commit([p_old1, p_old2], "Pilot papers", "2026-12-01T12:00:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/pilot/gate1_results.json",
            "2026-12-04T19:51:25+00:00",
            paper_ids=["2305.13062", "2402.02998"],
        )
        p_new = self._write_paper("2402.01149", annotated_at="2026-12-05T14:34:00+05:30")
        errors, summary = validate_files([p_old1, p_old2, p_new], pilot=True)
        self.assertEqual(errors, [])
        self.assertTrue(any("untracked" in w for w in summary["warnings"]))

    def test_included_paper_with_later_annotation_fails(self):
        self._init_git()
        p1 = self._write_paper("2305.13062", annotated_at="2026-12-01T10:00:00+00:00")
        p2 = self._write_paper("2402.01149", annotated_at="2026-12-05T10:00:00+00:00")
        self._commit([p1, p2], "Commit both", "2026-12-01T12:00:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/run1/gate1_results.json",
            "2026-12-04T12:00:00+00:00",
            paper_ids=["2305.13062", "2402.01149"],
        )
        errors, _ = validate_files([p1, p2], pilot=True)
        self.assertTrue(any("2402.01149_q01" in e and "does not precede retrieval output" in e for e in errors))
        self.assertFalse(any("2305.13062" in e for e in errors))

    def test_paper_in_multiple_outputs_checked_against_all_of_them(self):
        self._init_git()
        p1 = self._write_paper("2305.13062", annotated_at="2026-12-03T10:00:00+00:00")
        p2 = self._write_paper("2402.02998", annotated_at="2026-12-01T10:00:00+00:00")
        self._commit([p1, p2], "Commit before runs", "2026-12-01T12:00:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/run_early/gate1_results.json",
            "2026-12-02T12:00:00+00:00",
            paper_ids=["2305.13062", "2402.02998"],
        )
        self._write_scoped_result(
            "benchmark/outputs/run_late/gate1_results.json",
            "2026-12-04T12:00:00+00:00",
            paper_ids=["2305.13062", "2402.02998"],
        )
        errors, _ = validate_files([p1, p2], pilot=True)
        self.assertTrue(any("run_early" in e and "2305.13062_q01" in e for e in errors))
        self.assertFalse(any("run_late" in e and "2305.13062_q01" in e for e in errors))

    def test_paper_excluded_from_old_run_included_in_new_run_checks_only_new_run(self):
        self._init_git()
        p1 = self._write_paper("2305.13062", annotated_at="2026-12-01T10:00:00+00:00")
        p2 = self._write_paper("2402.01149", annotated_at="2026-12-05T10:00:00+00:00")
        self._commit([p1], "Commit p1", "2026-12-01T12:00:00+00:00")
        self._commit([p2], "Commit p2", "2026-12-05T10:05:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/pilot/gate1_results.json",
            "2026-12-04T12:00:00+00:00",
            paper_ids=["2305.13062"],
        )
        self._write_scoped_result(
            "benchmark/outputs/full/gate1_results.json",
            "2026-12-06T12:00:00+00:00",
            paper_ids=["2305.13062", "2402.01149"],
        )
        errors, _ = validate_files([p1, p2], pilot=True)
        self.assertEqual(errors, [])

    def test_git_commit_timestamp_check_follows_paper_specific_scope(self):
        self._init_git()
        p1 = self._write_paper("2305.13062", annotated_at="2026-12-01T10:00:00+00:00")
        p2 = self._write_paper("2402.01149", annotated_at="2026-12-01T10:00:00+00:00")
        p3 = self._write_paper("2212.10535", annotated_at="2026-12-01T10:00:00+00:00")
        p4 = self._write_paper("2111.08647", annotated_at="2026-12-01T10:00:00+00:00")
        p5 = self._write_paper("2402.02998", annotated_at="2026-12-01T10:00:00+00:00")
        self._commit([p1, p3, p4, p5], "Commit four", "2026-12-01T12:00:00+00:00")
        # Commit p2 AFTER pilot run (which excludes p2), BEFORE full run (which includes p2)
        self._commit([p2], "Commit p2 later", "2026-12-05T12:00:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/pilot/gate1_results.json",
            "2026-12-04T12:00:00+00:00",
            paper_ids=["2305.13062", "2402.02998"],
        )
        self._write_scoped_result(
            "benchmark/outputs/full/gate1_results.json",
            "2026-12-06T12:00:00+00:00",
            paper_ids=["2305.13062", "2402.01149", "2212.10535", "2111.08647", "2402.02998"],
        )
        errors, _ = validate_files([p1, p2, p3, p4, p5], pilot=False)
        self.assertEqual(errors, [])

    def test_missing_or_malformed_scope_warns_in_pilot_errors_in_full_and_does_not_apply_to_all(self):
        self._init_git()
        papers = [
            self._write_paper(f"2402.0000{i}", annotated_at="2026-12-05T10:00:00+00:00")
            for i in range(1, 6)
        ]
        self._commit(papers, "Commit papers", "2026-12-05T10:05:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/unscoped/gate1_results.json",
            "2026-12-01T12:00:00+00:00",
            raw_payload={"rankings": {}},
        )
        self._write_scoped_result(
            "benchmark/outputs/malformed/retrieval_results.json",
            "2026-12-01T12:00:00+00:00",
            raw_payload="{not valid json",
        )

        pilot_errors, pilot_summary = validate_files(papers[:2], pilot=True)
        self.assertEqual(pilot_errors, [])
        self.assertTrue(any("no identifiable paper scope" in w for w in pilot_summary["warnings"]))
        self.assertTrue(any("failed to parse retrieval output JSON" in w for w in pilot_summary["warnings"]))

        full_errors, _ = validate_files(papers, pilot=False)
        self.assertTrue(any("no identifiable paper scope" in e for e in full_errors))
        self.assertTrue(any("failed to parse retrieval output JSON" in e for e in full_errors))
        self.assertFalse(any("does not precede retrieval output" in e for e in full_errors))

    def test_exact_paper_id_matching_does_not_confuse_substrings(self):
        self._init_git()
        p_short = self._write_paper("2402.0114", annotated_at="2026-12-05T10:00:00+00:00")
        p_other = self._write_paper("2402.02998", annotated_at="2026-12-01T10:00:00+00:00")
        self._commit([p_other], "Commit p_other", "2026-12-01T12:00:00+00:00")
        self._commit([p_short], "Commit p_short", "2026-12-05T10:05:00+00:00")
        self._write_scoped_result(
            "benchmark/outputs/pilot/gate1_results.json",
            "2026-12-04T12:00:00+00:00",
            paper_ids=["2402.01149", "2402.02998"],
        )
        errors, _ = validate_files([p_short, p_other], pilot=True)
        self.assertEqual(errors, [])

    def test_qa_generation_report_excluded_from_retrieval_discovery(self):
        self._init_git()
        papers = [
            self._write_paper(f"2402.0000{i}", annotated_at="2026-12-01T10:00:00+00:00")
            for i in range(1, 6)
        ]
        self._commit(papers, "Commit papers", "2026-12-01T12:00:00+00:00")

        self._write_scoped_result(
            "benchmark/outputs/qa_generation_exploratory/qa_eval_results.json",
            "2026-12-02T12:00:00+00:00",
            raw_payload={
                "summary": {"experiment_type": "qa_generation_exploratory", "n_total_questions": 60},
                "per_question": [],
            },
        )
        self._write_scoped_result(
            "benchmark/outputs/exploratory_paper_scoped_v2/gate1_v2_results.json",
            "2026-12-04T12:00:00+00:00",
            paper_ids=[f"2402.0000{i}" for i in range(1, 6)],
        )

        errors, summary = validate_files(papers, pilot=False)
        self.assertEqual(errors, [])
        checked = [p.replace("\\", "/") for p in summary["retrieval_outputs_checked"]]
        self.assertNotIn("benchmark/outputs/qa_generation_exploratory/qa_eval_results.json", checked)
        self.assertIn("benchmark/outputs/exploratory_paper_scoped_v2/gate1_v2_results.json", checked)

    def test_unscoped_retrieval_results_json_still_detected(self):
        self._init_git()
        papers = [
            self._write_paper(f"2402.0000{i}", annotated_at="2026-12-01T10:00:00+00:00")
            for i in range(1, 6)
        ]
        self._commit(papers, "Commit papers", "2026-12-01T12:00:00+00:00")

        self._write_scoped_result(
            "benchmark/outputs/retrieval_results.json",
            "2026-12-04T12:00:00+00:00",
            raw_payload={"ok": True},
        )

        pilot_errors, pilot_summary = validate_files(papers[:2], pilot=True)
        self.assertEqual(pilot_errors, [])
        self.assertTrue(any("no identifiable paper scope" in w for w in pilot_summary["warnings"]))
        self.assertTrue(any("retrieval_results.json" in p for p in pilot_summary["retrieval_outputs_checked"]))

        full_errors, _ = validate_files(papers, pilot=False)
        self.assertTrue(any("no identifiable paper scope" in e and "retrieval_results.json" in e for e in full_errors))


if __name__ == "__main__":
    unittest.main()
