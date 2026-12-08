# Gate 1 Retrieval Benchmark Summary (PILOT SMOKE TEST)

**Corpus:** 2 papers, 67 chunks (`{'2305.13062': 32, '2402.02998': 35}`)
**Questions:** 18 total (`14` answerable, `4` unanswerable)

| Arm | All-Gold R@1 | All-Gold R@3 | All-Gold R@5 | All-Gold R@8 | All-Gold R@10 | All-Gold MRR | First-Gold R@5 | First-Gold MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.4286 | 0.6429 | 0.9286 | 0.9286 | 0.9286 | 0.6017 | 0.9286 | 0.6553 |
| `bm25` | 0.5000 | 0.7857 | 0.9286 | 1.0000 | 1.0000 | 0.6733 | 0.9286 | 0.7304 |
| `hybrid_rrf` | 0.7857 | 0.8571 | 1.0000 | 1.0000 | 1.0000 | 0.8571 | 1.0000 | 0.8750 |
