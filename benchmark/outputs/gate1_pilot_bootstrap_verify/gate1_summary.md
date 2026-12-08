# Gate 1 Retrieval Benchmark Summary (PILOT SMOKE TEST)

**Corpus:** 2 papers, 67 chunks (`{'2305.13062': 32, '2402.02998': 35}`)
**Questions:** 18 total (`14` answerable, `4` unanswerable)

| Arm | All-Gold R@1 | All-Gold R@3 | All-Gold R@5 | All-Gold R@8 | All-Gold R@10 | All-Gold MRR | First-Gold R@5 | First-Gold MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.4286 | 0.6429 | 0.9286 | 0.9286 | 0.9286 | 0.6017 | 0.9286 | 0.6553 |
| `bm25` | 0.5000 | 0.7857 | 0.9286 | 1.0000 | 1.0000 | 0.6733 | 0.9286 | 0.7304 |
| `hybrid_rrf` | 0.7857 | 0.8571 | 1.0000 | 1.0000 | 1.0000 | 0.8571 | 1.0000 | 0.8750 |

## Gate 1 Paired Bootstrap (`hybrid_rrf@8 - dense@5`, `1,000` resamples, `seed=42`, `percentile_95`)
- **Status:** `NOT_EVALUABLE` — Pilot-only corpus (2 papers, 14 answerable questions): not an official Gate 1 evaluation; criteria flags below are informational only.
- **Paired Answerable Questions:** `14`
- **Hybrid RRF @8 / Dense @5 / Diff:** `1.0` / `0.928571` / `0.071429`
- **95% Bootstrap CI:** `[0.0, 0.214286]`
- **Criteria Flags:** `{'hybrid_rrf_at_8_ge_0_90': True, 'improvement_ge_0_08': False, 'ci_lower_gt_0': False}`
