import unittest
from unittest import mock

import numpy as np

from benchmark.retrieval.statistics import (
    paired_bootstrap_gate1,
    paired_bootstrap_recall_diff,
)


def _make_eval(hits_by_qid: dict[str, tuple[bool, float, float]]) -> dict:
    """Build a minimal evaluate_gate1_arm-shaped dict: {qid: (answerable, hit_at_5, hit_at_8)}."""
    per_q = {}
    for qid, (ans, h5, h8) in hits_by_qid.items():
        if not ans:
            per_q[qid] = {"id": qid, "answerable": False}
        else:
            per_q[qid] = {
                "id": qid,
                "answerable": True,
                "cutoffs": {
                    "@5": {"all_gold_hit": h5},
                    "@8": {"all_gold_hit": h8},
                },
            }
    return {"per_question": per_q}


class TestGate1PairedBootstrap(unittest.TestCase):
    # 1. Equal retrieval performance -> diff=0, CI=[0,0], FAIL in full mode.
    def test_equal_performance_fails(self):
        h = _make_eval({f"q{i}": (True, 1.0, 1.0) for i in range(10)})
        d = _make_eval({f"q{i}": (True, 1.0, 1.0) for i in range(10)})
        res = paired_bootstrap_gate1(h, d, pilot=False)
        self.assertEqual(res["recall_diff"], 0.0)
        self.assertEqual(res["ci_lower"], 0.0)
        self.assertEqual(res["ci_upper"], 0.0)
        self.assertTrue(res["criteria"]["hybrid_rrf_at_8_ge_0_90"])
        self.assertFalse(res["criteria"]["improvement_ge_0_08"])
        self.assertFalse(res["criteria"]["ci_lower_gt_0"])
        self.assertEqual(res["status"], "FAIL")

    # 2. Hybrid improvement -> PASS in full mode, NOT_EVALUABLE in pilot mode.
    def test_hybrid_improvement_passes_full_and_not_evaluable_in_pilot(self):
        # 40 questions: hybrid@8=1.0 (40/40), dense@5=0.80 (32/40) -> diff=+0.20, ci_lower > 0
        h_map = {f"q{i:02d}": (True, 1.0, 1.0) for i in range(40)}
        d_map = {f"q{i:02d}": (True, 1.0 if i < 32 else 0.0, 1.0) for i in range(40)}
        h_map["q_unans"] = (False, 0.0, 0.0)
        d_map["q_unans"] = (False, 0.0, 0.0)

        res_full = paired_bootstrap_gate1(_make_eval(h_map), _make_eval(d_map), pilot=False)
        self.assertEqual(res_full["n_paired_questions"], 40)
        self.assertEqual(res_full["hybrid_rrf_at_8_recall"], 1.0)
        self.assertEqual(res_full["dense_at_5_recall"], 0.8)
        self.assertEqual(res_full["recall_diff"], 0.2)
        self.assertGreater(res_full["ci_lower"], 0.0)
        self.assertEqual(res_full["status"], "PASS")

        res_pilot = paired_bootstrap_gate1(_make_eval(h_map), _make_eval(d_map), pilot=True)
        self.assertEqual(res_pilot["status"], "NOT_EVALUABLE")
        self.assertTrue(all(res_pilot["criteria"].values()))

    # 3. Hybrid degradation -> FAIL.
    def test_hybrid_degradation_fails(self):
        h_map = {f"q{i}": (True, 1.0, 0.0 if i < 5 else 1.0) for i in range(20)}
        d_map = {f"q{i}": (True, 1.0, 1.0) for i in range(20)}
        res = paired_bootstrap_gate1(_make_eval(h_map), _make_eval(d_map), pilot=False)
        self.assertLess(res["recall_diff"], 0.0)
        self.assertLess(res["ci_lower"], 0.0)
        self.assertEqual(res["status"], "FAIL")

    # 4. Paired observations retained correctly.
    def test_paired_observations_preserved(self):
        # Identical marginal means (both 0.5) where every pair is identical [1,0,1,0...]
        # Paired diffs are all 0 -> CI=[0.0, 0.0]. Unpaired resampling would give non-zero CI!
        h = [1.0, 0.0] * 10
        d = [1.0, 0.0] * 10
        res = paired_bootstrap_recall_diff(h, d, n_resamples=1000, seed=42)
        self.assertEqual(res["ci_lower"], 0.0)
        self.assertEqual(res["ci_upper"], 0.0)

    # 5. Resampling uses exactly 1,000 replicates.
    def test_exact_1000_resamples_used(self):
        real_rng = np.random.default_rng(42)
        call_count = 0

        class _CountingRNG:
            def integers(self, low, high=None, size=None):
                nonlocal call_count
                call_count += 1
                return real_rng.integers(low, high, size=size)

        with mock.patch("benchmark.retrieval.statistics.np.random.default_rng", return_value=_CountingRNG()):
            res = paired_bootstrap_recall_diff([1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], n_resamples=1000, seed=42)
        self.assertEqual(call_count, 1000)
        self.assertEqual(res["n_resamples"], 1000)

    # 6. Deterministic reproducibility.
    def test_deterministic_reproducibility(self):
        h = [1.0] * 14
        d = [1.0] * 11 + [0.0] * 3
        r1 = paired_bootstrap_recall_diff(h, d, n_resamples=1000, seed=42)
        r2 = paired_bootstrap_recall_diff(h, d, n_resamples=1000, seed=42)
        self.assertEqual(r1, r2)

    # 7. Empty answerable-question input -> NOT_EVALUABLE.
    def test_empty_answerable_input_not_evaluable(self):
        only_unans = _make_eval({"u1": (False, 0.0, 0.0), "u2": (False, 0.0, 0.0)})
        res = paired_bootstrap_gate1(only_unans, only_unans, pilot=False)
        self.assertEqual(res["n_paired_questions"], 0)
        self.assertIsNone(res["ci_lower"])
        self.assertEqual(res["status"], "NOT_EVALUABLE")

    # 8. Missing or malformed question-level results raise ValueError.
    def test_missing_or_malformed_inputs_raise(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1({}, {"per_question": {}})
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1(_make_eval({"q1": (True, 1.0, 1.0)}), _make_eval({"q2": (True, 1.0, 1.0)}))
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1({"per_question": {"q1": {"answerable": True}}}, _make_eval({"q1": (True, 1.0, 1.0)}))
        with self.assertRaises(ValueError):
            paired_bootstrap_recall_diff([1.0], [1.0, 0.0])

    # 9. CI boundary handling: ci_lower == 0.0 must FAIL (> 0 required).
    def test_ci_lower_zero_boundary_fails(self):
        # With 1 improvement out of 20, 2.5th percentile of 1000 resamples is 0.0 -> must fail ci_lower > 0
        h = [1.0] * 20
        d = [0.0] + [1.0] * 19
        res = paired_bootstrap_gate1(
            _make_eval({f"q{i}": (True, 1.0, h[i]) for i in range(20)}),
            _make_eval({f"q{i}": (True, d[i], 1.0) for i in range(20)}),
            pilot=False,
        )
        self.assertEqual(res["ci_lower"], 0.0)
        self.assertFalse(res["criteria"]["ci_lower_gt_0"])
        self.assertEqual(res["status"], "FAIL")

    # 10. Unrounded boundary decisions: positive CI < 5e-7 passes, < 0.90 / < 0.08 fail even if rounding matches.
    def test_unrounded_thresholds_govern_acceptance_decisions(self):
        h = _make_eval({f"q{i}": (True, 1.0, 1.0) for i in range(10)})
        d = _make_eval({f"q{i}": (True, 0.0 if i < 2 else 1.0, 1.0) for i in range(10)})

        # ci_lower = 1e-9 (< 0.0000005) rounds to 0.0, but unrounded > 0.0 must PASS
        with mock.patch("benchmark.retrieval.statistics.np.percentile", return_value=np.array([1e-9, 0.4])):
            res = paired_bootstrap_gate1(h, d, pilot=False)
        self.assertEqual(res["ci_lower"], 0.0)
        self.assertTrue(res["criteria"]["ci_lower_gt_0"])
        self.assertEqual(res["status"], "PASS")

        # hybrid_r8 = 0.90 - 1e-8 rounds to 0.9, but unrounded < 0.90 must FAIL
        raw_below_90 = {
            "n_paired_questions": 10,
            "n_resamples": 1000,
            "seed": 42,
            "ci_method": "percentile_95_linear",
            "percentile_method": "linear",
            "numpy_version": np.__version__,
            "hybrid_rrf_at_8_recall": 0.90 - 1e-8,
            "dense_at_5_recall": 0.70,
            "recall_diff": 0.20 - 1e-8,
            "ci_lower": 0.05,
            "ci_upper": 0.35,
        }
        with mock.patch("benchmark.retrieval.statistics._compute_raw_bootstrap", return_value=raw_below_90):
            res_90 = paired_bootstrap_gate1(h, d, pilot=False)
        self.assertEqual(res_90["hybrid_rrf_at_8_recall"], 0.9)
        self.assertFalse(res_90["criteria"]["hybrid_rrf_at_8_ge_0_90"])
        self.assertEqual(res_90["status"], "FAIL")

        # recall_diff = 0.08 - 1e-8 rounds to 0.08, but unrounded < 0.08 must FAIL
        raw_below_08 = {
            **raw_below_90,
            "hybrid_rrf_at_8_recall": 0.95,
            "dense_at_5_recall": 0.87 + 1e-8,
            "recall_diff": 0.08 - 1e-8,
        }
        with mock.patch("benchmark.retrieval.statistics._compute_raw_bootstrap", return_value=raw_below_08):
            res_08 = paired_bootstrap_gate1(h, d, pilot=False)
        self.assertEqual(res_08["recall_diff"], 0.08)
        self.assertFalse(res_08["criteria"]["improvement_ge_0_08"])
        self.assertEqual(res_08["status"], "FAIL")

    # 11. Complete question-set identity (including unanswerable) & row schema checks.
    def test_question_set_identity_and_row_validation(self):
        # Missing unanswerable question in dense
        h = _make_eval({"q1": (True, 1.0, 1.0), "u1": (False, 0.0, 0.0)})
        d = _make_eval({"q1": (True, 1.0, 1.0)})
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1(h, d)

        # Inconsistent answerable flag
        d_inconsistent = _make_eval({"q1": (True, 1.0, 1.0), "u1": (True, 0.0, 0.0)})
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1(h, d_inconsistent)

        # Malformed row (not a dict)
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1({"per_question": {"q1": "bad"}}, _make_eval({"q1": (True, 1.0, 1.0)}))

        # Missing or non-bool answerable
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1({"per_question": {"q1": {"cutoffs": {}}}}, _make_eval({"q1": (True, 1.0, 1.0)}))
        with self.assertRaises(ValueError):
            paired_bootstrap_gate1({"per_question": {"q1": {"answerable": "yes"}}}, _make_eval({"q1": (True, 1.0, 1.0)}))

    # 12. Reject NaN, inf, out-of-range, bool, and malformed hit values.
    def test_invalid_binary_hit_observations_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf"), -0.1, 0.5, 2.0, True, "1"):
            with self.assertRaises(ValueError):
                paired_bootstrap_recall_diff([bad], [1.0])
            h = _make_eval({"q1": (True, 1.0, bad)})
            d = _make_eval({"q1": (True, 1.0, 1.0)})
            with self.assertRaises(ValueError):
                paired_bootstrap_gate1(h, d)

    # 13. Explicit linear percentile & numpy version recorded.
    def test_percentile_method_and_numpy_version_recorded(self):
        res = paired_bootstrap_recall_diff([1.0, 1.0, 0.0], [1.0, 0.0, 0.0], n_resamples=1000, seed=42)
        self.assertEqual(res["ci_method"], "percentile_95_linear")
        self.assertEqual(res["percentile_method"], "linear")
        self.assertEqual(res["numpy_version"], np.__version__)


if __name__ == "__main__":
    unittest.main()
