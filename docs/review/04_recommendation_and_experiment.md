# Phase 4: Belief Revisions, Offline Measurements, Architecture & Next Experiment

---

## 1. Belief Revisions, Unmeasured Claims & Reproducibility Audit

| Earlier Claim (Source) | Status After Measurements | Evidence (Precision & Recall Stated Together) |
| :--- | :--- | :--- |
| "A 3B generative model is the wrong tool for evidence selection" (Phase 2) | **Revised (nuanced)** | Single-stage Qwen (Approach A, `win-1`) achieved **`uP=0.5164, uR=0.8000`** (`sP=0.4514, sR=0.7456`), outperforming `RRF_prefix + win-1` (`uP=0.4239, uR=0.6756` from `N_A_pre`; `uP=0.5133, uR=0.6756` at `<=N_A_post`) and single-query `CrossEncoder + win-1` (`uP=0.4860, uR=0.7044` from `N_A_pre`) `[MEASURED: phase4_results.json]`. At matched `N_A_pre` (`38` units), `CrossEncoder` nearly matched Qwen pre-exp (`uP=0.5902, uR=0.5333` vs `uP=0.6172, uR=0.6244`; `sP=0.5817, sR=0.5884` vs `sP=0.5739, sR=0.5281`). **What actually failed** was multi-stage/decomposition Qwen (Cond B `uP=0.4682, uR=0.7333`; Cond C `uP=0.1934, uR=0.4044`) and multi-target/figure queries (`qa_10`). |
| "Hybrid RRF is experimental / in `app/`" (Brief) | **Revised (false in `app/`)** | `app/retrieval/hybrid.py` is `0` bytes `[CODE]`; `Hybrid_RRF` existed only in `debug/task89_evaluation*.py` on `gold_queries.json`. |
| "Chunking truncates gold spans" (Phase 1 hypothesis) | **Revised (false for current 5 QA)** | `6/26` chunks exceed `512` BGE tokens (`516`–`960` tokens), but `0/10` gold spans in the `5` QA questions fall in a truncated tail `[MEASURED: BGE tokenizer]`. |
| "Cross-encoder fits in 6 GB VRAM with fast GPU latency" (Phase 3) | **Unmeasured on GPU (CPU-only `.venv`)** | `.venv` has `torch 2.15.0+cpu` (`cuda_ver=None`, `cuda_avail=False`) `[MEASURED]`. `BAAI/bge-reranker-base` (`278M` params) ran on **CPU** (`0` MB VRAM, mean `8.08s/query` over `~58` pairs). GPU FP16 testing would require reinstalling `torch` with a CUDA wheel (e.g. `cu124`) in `.venv`; environment was left untouched. |
| "Deterministic multi-target routing generalizes" (Phase 4) | **`[DEV-ONLY]`** | Informed by `qa_06`/`qa_10`; achieved `uP=0.4548, uR=0.7822` (`sP=0.3891, sR=0.7643`) with `win-1` from `N_A_pre` on `n=5`, unverified on held-out queries. |
| "Answer correctness & abstention improve" (Brief) | **Unmeasured** | No unit-level pipeline is wired into `ResearchQA.answer` + `qa_evaluator.py`. |

### Explicit Provenance & Deviation Statements
1. **`gold_queries.json` provenance:** Committed alongside `debug/task89_evaluation.py` (`7dc6b57`), where Query 1's `4` `gold_substrings` were expanded *after* inspecting Abstract/Background retrieval output (`[CODE: debug/task89_evaluation.py:6]`). `7/10` queries (`gq_02,03,04,06,08,09,10`) overlap the `5` QA topics.
2. **Deviations from `03a_preregistration.md`:** Zero hyperparameters, BM25 tokenizers, `K_RRF=60`, or prefix formats (`Section | Prev | Unit | Next`) were changed. Phase 4 added `R@8` to the chunk table and switched the Phase 4 sentence candidate pool from Dense `top-5/10/26` to **Hybrid RRF `top-5`**.
3. **Script-to-artifact provenance:** `docs/review/scratch/phase4_results.json` comes from a completed run (`task-843`, exit code `0`) of the final, unedited `docs/review/scratch/phase4_measurements.py`.

---

## 2. Additional Offline Measurements (`docs/review/scratch/phase4_results.json`)

### 2.1 Chunk-Level Dense vs. BM25 vs. Hybrid RRF (`k_rrf = 60`)

| Dataset | Method | R@1 | R@3 | R@5 | R@8 | R@10 | MRR | Missed Queries (`rank > 5` or `None`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gold_queries.json` (`n=10`) | Dense | `0.7000` | `0.7000` | `0.8000` | `0.8000` | `0.8000` | `0.7327` | `gq_01` (`13`), `gq_06` (`None`) |
| `gold_queries.json` (`n=10`) | BM25 | `0.7000` | `0.8000` | `0.9000` | `0.9000` | `0.9000` | `0.7700` | `gq_06` (`None`) |
| `gold_queries.json` (`n=10`) | **Hybrid RRF** | `0.7000` | **`0.9000`** | **`0.9000`** | **`0.9000`** | **`0.9000`** | **`0.7833`** | `gq_06` (`None`) |
| `QA` (`n=5`, first gold) | Dense | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `1.0000` | `0.8500` | — |
| `QA` (`n=5`, first gold) | BM25 | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | — |
| `QA` (`n=5`, first gold) | Hybrid RRF | `0.8000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.9000` | — |
| `QA` (`n=5`, **all gold**) | Dense | `0.4000` | `0.4000` | `0.8000` | `1.0000` | `1.0000` | `0.5333` | `qa_10` (`chunk_24` at rank `6`) |
| `QA` (`n=5`, **all gold**) | BM25 | `0.6000` | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `0.6952` | `qa_10` (`chunk_25` at rank `7`) |
| `QA` (`n=5`, **all gold**) | **Hybrid RRF** | `0.4000` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | `0.6667` | **None** (`0` misses) |

### 2.2 Hybrid Top-5 vs. Dense Top-5 Identity
`identical_ordered = False` and `identical_set = False` for **all `5` QA questions** (`qa_01, qa_02, qa_03, qa_06, qa_10`) `[MEASURED: phase4_results.json]`. Existing Qwen outputs (dense top-5) are not reusable on hybrid top-5; **all `5` questions** would require live Qwen reruns.

### 2.3 Fair Ranker Comparison & Cross-Encoder (`BAAI/bge-reranker-base`) on Hybrid Top-5

Cross-encoder measured specs: `BAAI/bge-reranker-base`, `278,044,417` params, `device='cpu'`, `peak_vram_mb=0.0`, latencies `[9.31, 9.72, 9.06, 7.75, 4.57]`s (mean `8.0817`s) `[MEASURED: phase4_results.json]`.

| Method (Hybrid Top-5 Pool) | Regime | Sum `n` | Macro uP | Macro uR | Macro sP | Macro sR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Approach A (Dense Top-5 Ref)** | Pre-exp (`N_A_pre`) | `38` | **`0.6172`** | **`0.6244`** | `0.5739` | `0.5281` |
| `BM25` | Raw at `N_A_pre` | `38` | `0.3635` | `0.3289` | `0.2961` | `0.3226` |
| `BGE_prefix` | Raw at `N_A_pre` | `38` | `0.5318` | `0.4311` | `0.4874` | `0.4304` |
| `RRF_prefix` | Raw at `N_A_pre` | `38` | `0.5035` | `0.4689` | `0.4427` | `0.4993` |
| `CrossEncoder` | Raw at `N_A_pre` | `38` | `0.5902` | `0.5333` | **`0.5817`** | **`0.5884`** |
| `CE + MultiTarget` `[DEV-ONLY]` | Raw at `N_A_pre` | `38` | `0.5921` | `0.6111` | `0.5682` | **`0.6565`** |
| **Approach A (Dense Top-5 Ref)** | Post-exp (`N_A_post`) | `51` | **`0.5164`** | **`0.8000`** | **`0.4514`** | `0.7456` |
| `BM25` + `win1` | Expanded from `N_A_pre` | `83` | `0.3591` | `0.6911` | `0.2716` | `0.6674` |
| `BGE_prefix` + `win1` | Expanded from `N_A_pre` | `64` | `0.4454` | `0.6911` | `0.3787` | `0.6929` |
| `RRF_prefix` + `win1` | Expanded from `N_A_pre` | `73` | `0.4239` | `0.6756` | `0.3196` | `0.6389` |
| `CrossEncoder` + `win1` | Expanded from `N_A_pre` | `68` | `0.4860` | `0.7044` | `0.4563` | `0.6963` |
| `RRF_prefix` + `win1` | Matched post-exp (`<= N_A_post`) | `47` | `0.5133` | `0.6756` | `0.3891` | `0.6389` |
| `CrossEncoder` + `win1` | Matched post-exp (`<= N_A_post`) | `48` | `0.4535` | `0.5644` | `0.4135` | `0.5418` |
| `CE + MultiTarget` + `win1` `[DEV-ONLY]` | Expanded from `N_A_pre` | `69` | `0.4548` | `0.7822` | `0.3891` | **`0.7643`** |

**Matched-budget P/R trade-off:** At matched pre-expansion size (`38` units), `CrossEncoder` trades `-0.0270` precision / `-0.0911` unit recall against Approach A (`uP=0.5902, uR=0.5333` vs `0.6172, 0.6244`) while gaining `+0.0603` span recall (`0.5884` vs `0.5281`). At matched post-expansion size (`<=51` units), `RRF_prefix + win1` achieves nearly identical precision (`uP=0.5133` vs `0.5164`) at `-0.1244` recall (`0.6756` vs `0.8000`).

### 2.4 Query-Retrievable vs. Connective Gold Units
Across `33` gold units (using `CrossEncoder` top-10 on hybrid top-5):
- `query_retrievable` (`CE rank <= 10`): `17/33` (`51.5%`); `CrossEncoder` top-10 recall on these is `1.0000` (`qa_01,02,03,10`).
- `connective_recoverable` (`CE rank > 10`, recovered by `win-1` from retrievable gold): `5/33` (`15.2%`).
- `missed_by_top10_and_exp`: `11/33` (`33.3%`: `6` in `qa_06`, `2` in `qa_01`, `2` in `qa_03`, `1` in `qa_10`).

---

## 3. Part 1: Recommended Architecture

```
Query
  ├─► [Deterministic] Figure/Table/Section & Clause Parser (Arm (c); 04a spec)                   [DEV-ONLY]
  ├─► [Encoder + Deterministic] Hybrid Chunk Retrieval: BGE-small + BM25 → RRF (k=60), top-k=8    [MEASURED]
  ├─► [Deterministic] Lossless Unit Segmentation (segment_chunk_structured, prefixed units)         [MEASURED]
  ├─► [Encoder] Cross-Encoder Reranker (bge-reranker-base on prefixed units) → DIRECT evidence     [MEASURED]
  ├─► [Deterministic] Paragraph-Aware Window-1 Expansion → SUPPORTING context (tagged separately)  [MEASURED]
  └─► [LLM: Qwen 2.5 3B] Grounded Answer Synthesis + Citation Validation (Citation / QAResponse)  [CODE]
```

- **Component classification:** Deterministic (segmentation, BM25, RRF, `04a` parser, `expand_structured_units`, Pydantic citation validation); Encoder (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`); LLM (`qwen2.5:3b` for final synthesis/abstention only).
- **Multi-paper extension:** Add `paper_id` + `section_path` metadata filtering and per-paper candidate quotas before cross-encoder scoring `[HYPOTHESIS]`.
- **Evidence Unit Data Structure (sketch):** `EvidenceUnit(unit_id, paper_id, chunk_id, section_path, char_start, char_end, kind: Literal["prose","caption","equation","table"], parent_paragraph_id, prev_unit_id, next_unit_id, figure_table_ref, role: Literal["direct","supporting"])`.

---

## 4. Part 2: Evaluation Design & Annotation Protocol

- **Corpus & Distractors:** `5`–`8` free arXiv CS/ML papers (`~150`–`300` chunks) so distractor papers create realistic retrieval competition.
- **Dataset Size & Taxonomy (`n = 40` minimum for Gate 1/2, `~60` target across `6` types):** `definition`, `numeric_fact`, `figure_table_specific`, `multi_target`, `cross_paper_comparison`, plus **`>= 4` unanswerable questions** for abstention.
- **Annotation Protocol (Pre-Retrieval Gold):**
  All gold annotations must be written **directly from the PDF/segmented chunks BEFORE any retrieval or model output is viewed**. Each gold unit is labeled at the sentence-unit level as **`direct`** (the minimal sentence(s) that explicitly state the answer or requested figure/numeric fact) or **`supporting`** (adjacent definitions, variable explanations, or conditions required to interpret a `direct` unit without ambiguity). *Worked Example 1 (`qa_02`):* `"To counteract this effect, we scale the dot products by 1/√dk."` (`chunk_6::S14`) is **`direct`** (states the mechanism), while `"We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients."` (`chunk_6::S13`) is **`supporting`** (states the prerequisite cause). *Worked Example 2 (`qa_01`):* `"Encoder: The encoder is composed of a stack of N = 6 identical layers."` (`chunk_5::S3`) is **`direct`**, whereas `"To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension dmodel = 512."` (`chunk_5::S8`) is **`direct`** for dimensionality while `"That is, the output of each sub-layer is LayerNorm(x + Sublayer(x))..."` (`chunk_5::S7`) is **`supporting`**.
- **Self-Consistency & Hygiene:** Re-annotate `10` randomly sampled questions **after `>= 7` days** without viewing original labels (target Cohen's $\kappa \ge 0.80$). Gold files reside strictly outside `app/` and never enter runtime paths. Report separate metrics (chunk `R@k`, selection P/R on `direct`, expansion P/R on `direct+supporting`, answer correctness, citation validity, abstention F1) with `1,000`-resample paired bootstrap `95%` CIs.

---

## 5. Part 3: Next Experiment (Two Pre-Registered Gates)

### Power Analysis (`n = 40` Held-Out Questions, 5 ArXiv Papers)
Dev paired SDs (`n=5`, noisy) ranged from `SD = 0.149` (unit recall `A vs B`) to `SD = 0.286`–`0.536` (unit precision). Assuming two-sided paired t-test ($\alpha = 0.05$, $80\%$ power, $t_{\text{crit}} + t_{\text{power}} \approx 2.874$ at $df=39$):

| Assumed Paired SD | Detectable Diff (`MDE`) at `n=40` | Required `n` for $\Delta = 0.05$ | Required `n` for $\Delta = 0.08$ | Required `n` for $\Delta = 0.10$ |
| :---: | :---: | :---: | :---: | :---: |
| `0.15` | `0.0682` | `74` | `29` | `19` |
| `0.20` | `0.0909` | `130` | `51` | `33` |
| `0.25` | `0.1136` | `204` | `80` | `51` |
| `0.30` | `0.1363` | `293` | `115` | `74` |

**Implication:** `n = 40` CAN detect `>= +0.08` chunk recall gains if `SD <= 0.17` (`MDE <= 0.077`), and `>= 0.11` unit P/R differences at `SD = 0.25`, **but cannot statistically confirm `±0.05` non-inferiority** (which requires `n = 74`–`204`).

### Gate 1 (Offline Chunk Candidate Generation)
- **Compare:** `Dense (BGE-small)` vs `BM25` vs `Hybrid RRF (k=60)` at `k ∈ {5, 8, 10}`.
- **Acceptance:** `Hybrid RRF @ 8` achieves `All-Gold Chunk Recall >= 0.90` and beats `Dense @ 5` by `>= +0.08` (paired bootstrap lower 95% CI `> 0`).
- **If Gate 1 fails:** Chunk truncation/boundaries are the bottleneck; test `250`-token paragraph-aware chunking before reranking.

### Gate 2 (Unit Selection at Matched Output Budget + `win-1` Expansion)
- **Arms** (identical Gate-1 pool, identical `expand_structured_units(window_size=1)`, matched post-expansion budget):
  - **(a)** `RRF_prefix + win-1`
  - **(b)** `BAAI/bge-reranker-base + win-1`
  - **(c)** `BAAI/bge-reranker-base + 04a multi-target routing + win-1` (unchanged from `docs/review/04a_multitarget_spec.md`; first held-out test)
  - **(d)** `Qwen single-stage` (Approach A) reference arm — live Qwen permitted for **(d) only**, recording `seed=42`, `temperature=0.1`, `num_ctx=4096` (explicitly fixed).
- **Reporting & Acceptance:** Report **both Precision and Recall** (`direct` and `direct+supporting`) for every arm. Arm `(b)` or `(c)` passes if it achieves `Direct+Supporting Recall >= 0.75` and `Precision >= 0.48` at matched budget, with `<= 0.05` recall gap vs `(d)` (noting `n=40` power caveat above).
- **Failure outcomes:** If `(c)` beats `(b)` on multi-target questions (`ΔR >= +0.10`), adopt `(c)`; if `(b)`/`(c)` fail on connective sentences, test `small-to-big` paragraph indexing; if `(d)` beats `(b)`/`(c)` on both P and R by `> 0.10`, retain single-stage Qwen on Hybrid `top-8` rather than replacing it.
- **Optional later work (not in mandatory path):** `250`-token re-chunking, CUDA PyTorch FP16 reranker benchmarking.
