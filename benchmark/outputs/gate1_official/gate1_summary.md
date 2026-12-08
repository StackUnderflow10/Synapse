# Gate 1 Retrieval Benchmark Summary (FULL)

**Corpus:** 5 papers, 170 chunks (`{'2111.08647': 26, '2212.10535': 51, '2305.13062': 32, '2402.01149': 26, '2402.02998': 35}`)
**Questions:** 60 total (`50` answerable, `10` unanswerable)

| Arm | All-Gold R@1 | All-Gold R@3 | All-Gold R@5 | All-Gold R@8 | All-Gold R@10 | All-Gold MRR | First-Gold R@5 | First-Gold MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.3600 | 0.6000 | 0.7000 | 0.7800 | 0.8000 | 0.5158 | 0.7400 | 0.5907 |
| `bm25` | 0.5800 | 0.7800 | 0.8600 | 0.9400 | 0.9400 | 0.6997 | 0.9000 | 0.7819 |
| `hybrid_rrf` | 0.5800 | 0.7800 | 0.8400 | 0.8800 | 0.8800 | 0.6897 | 0.8800 | 0.7580 |

## Gate 1 Paired Bootstrap (`hybrid_rrf@8 - dense@5`, `1,000` resamples, `seed=42`, `percentile_95_linear`)
- **Status:** `FAIL` — One or more preregistered Gate 1 acceptance criteria failed.
- **Paired Answerable Questions:** `50`
- **Hybrid RRF @8 / Dense @5 / Diff:** `0.88` / `0.7` / `0.18`
- **95% Bootstrap CI:** `[0.08, 0.3]`
- **Criteria Flags:** `{'hybrid_rrf_at_8_ge_0_90': False, 'improvement_ge_0_08': True, 'ci_lower_gt_0': True}`
