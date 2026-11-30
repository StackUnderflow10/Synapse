import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from benchmark.validate import validate_files, main as validate_main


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
            json.dump({}, f)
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
            json.dump({"paper_id": paper_id, "arxiv_id": paper_id, "extracted_text_path": ext_rel, "questions": qs}, f)
        return p_rel, ext_rel

    def _write_retrieval_output(self, iso_date: str) -> str:
        os.makedirs("benchmark/outputs", exist_ok=True)
        rp = "benchmark/outputs/retrieval_run.json"
        with open(rp, "w", encoding="utf-8") as f:
            json.dump({"ok": True}, f)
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
            self._write_retrieval_output("2026-11-15T10:00:00+00:00")
            errors, _ = validate_files([p_out, p2], pilot=False)
            self.assertTrue(any("outside Git repository" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
