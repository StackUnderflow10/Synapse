# Exploratory Paper-Scoped Retrieval Summary

> **Notice:** This is an **exploratory paper-scoped experiment** (each paper indexed and ranked independently against its own chunks). It is **not** a replication of the frozen global-corpus Gate 1 protocol, and no official Gate 1 PASS/FAIL decision is computed or reported.

**Corpus:** 5 papers, 170 total chunks (`{'2111.08647': 26, '2212.10535': 51, '2305.13062': 32, '2402.01149': 26, '2402.02998': 35}`)
**Questions:** 60 total (`50` answerable, `10` unanswerable)

## All-Gold Recall, First-Gold Recall, Mean Span Recall, and MRR by Cutoff

| Arm | Cutoff | All-Gold Recall | First-Gold Recall | Mean Span Recall | All-Gold MRR | First-Gold MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | `@1` | 0.4400 | 0.5400 | 0.4933 | 0.5919 | 0.6699 |
| `dense` | `@3` | 0.6800 | 0.7400 | 0.7040 | 0.5919 | 0.6699 |
| `dense` | `@5` | 0.7600 | 0.8200 | 0.7840 | 0.5919 | 0.6699 |
| `dense` | `@8` | 0.8200 | 0.8800 | 0.8440 | 0.5919 | 0.6699 |
| `dense` | `@10` | 0.8800 | 0.9000 | 0.8867 | 0.5919 | 0.6699 |
| `bm25` | `@1` | 0.5000 | 0.6000 | 0.5467 | 0.6686 | 0.7435 |
| `bm25` | `@3` | 0.7800 | 0.8600 | 0.8167 | 0.6686 | 0.7435 |
| `bm25` | `@5` | 0.8600 | 0.9200 | 0.8867 | 0.6686 | 0.7435 |
| `bm25` | `@8` | 0.9400 | 0.9600 | 0.9533 | 0.6686 | 0.7435 |
| `bm25` | `@10` | 0.9600 | 0.9800 | 0.9733 | 0.6686 | 0.7435 |
| `hybrid_rrf` | `@1` | 0.5200 | 0.6000 | 0.5633 | 0.6775 | 0.7455 |
| `hybrid_rrf` | `@3` | 0.8000 | 0.8600 | 0.8300 | 0.6775 | 0.7455 |
| `hybrid_rrf` | `@5` | 0.8800 | 0.9200 | 0.9000 | 0.6775 | 0.7455 |
| `hybrid_rrf` | `@8` | 0.9000 | 0.9400 | 0.9200 | 0.6775 | 0.7455 |
| `hybrid_rrf` | `@10` | 0.9200 | 0.9600 | 0.9400 | 0.6775 | 0.7455 |
