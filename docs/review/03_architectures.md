# Phase 3: Additional Offline Reporting & Architecture Alternatives

> **In-Sample / Dev Notice:** All `5` QA questions (`qa_01, qa_02, qa_03, qa_06, qa_10`) are in-sample/dev examples (see `docs/review/03a_preregistration.md`). All deterministic measurements below were produced by `docs/review/scratch/phase3_audit.py` and `docs/review/scratch/print_phase3_summary.py`, saved in `docs/review/scratch/phase3_results.json`.

---

## Part A: Additional Offline Reporting (Existing Artifacts & Pre-Registered Computations)

### 1. Pre-Expansion vs. Post-Expansion, Span-Level P/R, and Ceiling-Normalized Recall (A, B, C)

Denominator for corpus recall = all `33` gold units across the `26` chunks (`qa_01=10, qa_02=2, qa_03=6, qa_06=6, qa_10=9`). Top-5 oracle ceiling (`ceil5`): `1.0000` for `qa_01,02,03,06` and `0.5556` (`5/9`) for `qa_10` ([MEASURED: docs/review/scratch/phase3_results.json]).

| QID | Cond | Pre-Exp `n` | Pre Unit P / R | Post-Exp `n` | Post Unit P / R | Post Span P / R | Post Ceiling-Norm R (`R / ceil5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qa_01` | A | `10` | `0.9000 / 0.9000` | `11` | `0.9091 / 1.0000` | `0.8392 / 0.9920` | `1.0000` |
| `qa_01` | B | `38` | `0.2632 / 1.0000` | `38` | `0.2632 / 1.0000` | `0.2384 / 0.9920` | `1.0000` |
| `qa_01` | C | `21` | `0.0952 / 0.2000` | `31` | `0.0968 / 0.3000` | `0.0658 / 0.2070` | `0.3000` |
| `qa_02` | A | `2` | `0.5000 / 0.5000` | `5` | `0.4000 / 1.0000` | `0.4021 / 0.9956` | `1.0000` |
| `qa_02` | B | `14` | `0.1429 / 1.0000` | `14` | `0.1429 / 1.0000` | `0.1264 / 0.9956` | `1.0000` |
| `qa_02` | C | `2` | `0.0000 / 0.0000` | `3` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | `0.0000` |
| `qa_03` | A | `3` | `1.0000 / 0.5000` | `6` | `0.6667 / 0.6667` | `0.4521 / 0.4260` | `0.6667` |
| `qa_03` | B | `6` | `0.6667 / 0.6667` | `11` | `0.3636 / 0.6667` | `0.2307 / 0.4260` | `0.6667` |
| `qa_03` | C | `26` | `0.1538 / 0.6667` | `27` | `0.1481 / 0.6667` | `0.0880 / 0.4260` | `0.6667` |
| `qa_06` | A | `17` | `0.3529 / 1.0000` | `18` | `0.3333 / 1.0000` | `0.3481 / 0.9790` | `1.0000` |
| `qa_06` | B | `3` | `0.6667 / 0.3333` | `7` | `0.5714 / 0.6667` | `0.6997 / 0.7485` | `0.6667` |
| `qa_06` | C | `5` | `0.6000 / 0.5000` | `10` | `0.5000 / 0.8333` | `0.5553 / 0.9464` | `0.8333` |
| `qa_10` | A | `6` | `0.3333 / 0.2222` | `11` | `0.2727 / 0.3333` | `0.2155 / 0.3354` | `0.6000` |
| `qa_10` | B | `2` | `1.0000 / 0.2222` | `3` | `1.0000 / 0.3333` | `0.9889 / 0.3354` | `0.6000` |
| `qa_10` | C | `5` | `0.2000 / 0.1111` | `9` | `0.2222 / 0.2222` | `0.1436 / 0.1997` | `0.4000` |
| **Macro** | **A** | `38` | `0.6172 / 0.6244` | `51` | **`0.5164 / 0.8000`** | `0.4514 / 0.7456` | `0.8533` |
| **Macro** | **B** | `63` | `0.5479 / 0.6444` | `73` | `0.4682 / 0.7333` | `0.4568 / 0.6995` | `0.7867` |
| **Macro** | **C** | `59` | `0.2098 / 0.2956` | `80` | `0.1934 / 0.4044` | `0.1705 / 0.3558` | `0.4400` |

**Takeaway:** Span-level P/R tracks unit-level P/R closely (`A_post` `0.4514/0.7456` vs `0.5164/0.8000`), showing the gap is NOT merely a unit-boundary artifact. Expansion consistently trades precision for recall (e.g. A: `P` drops `0.6172 -> 0.5164`, `R` rises `0.6244 -> 0.8000`).

### 2. Chunk-Level Dense vs. BM25 vs. Hybrid RRF (`k_rrf = 60`)

| Dataset | Method | R@1 | R@3 | R@5 | R@10 | MRR | Misses (`rank > 5` or `None`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gold_queries.json` (`n=10`) | Dense | `0.7000` | `0.7000` | `0.8000` | `0.8000` | `0.7327` | `gq_01` (rank `13`), `gq_06` (`None`, `"1/√dk"` exact symbol) |
| `gold_queries.json` (`n=10`) | BM25 | `0.7000` | `0.8000` | `0.9000` | `0.9000` | `0.7700` | `gq_06` (`None`) |
| `gold_queries.json` (`n=10`) | **Hybrid RRF** | `0.7000` | **`0.9000`** | **`0.9000`** | **`0.9000`** | **`0.7833`** | `gq_06` (`None`) |
| `QA Set` (`n=5`, first gold) | Dense | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `0.8500` | `qa_10` `chunk_24` at rank `6` (all-gold `R@5` miss) |
| `QA Set` (`n=5`, first gold) | BM25 | **`1.0000`** | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | `qa_10` `chunk_25` at rank `7` (all-gold `R@5` miss) |
| `QA Set` (`n=5`, first gold) | **Hybrid RRF** | `0.8000` | **`1.0000`** | **`1.0000`** | **`1.0000`** | `0.9000` | **None** (all gold chunks in `top-5`) |

([MEASURED: docs/review/scratch/phase3_results.json]). Note on `gold_queries.json` provenance: committed alongside `task89_evaluation.py` (`7dc6b57`), where Query 1's `4` `gold_substrings` were expanded after inspecting Abstract/Background retrieval (`[CODE: debug/task89_evaluation.py:6]`); `7/10` queries overlap the `5` QA topics (`gq_02,03,04,06,08,09,10`).

### 3. Paired Per-Question Differences (Undecidability at `n = 5`)

| Comparison (Post-Exp) | Metric | Per-Question Diffs (`qa_01,02,03,06,10`) | Mean Diff | SD | 95% Paired t-CI (`df=4`) | Decidable at $\alpha=0.05$? |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `A_post - B_post` | Unit P | `[+0.6459, +0.2571, +0.3031, -0.2381, -0.7273]` | `+0.0481` | `0.5360` | `±0.6655` | **No** (crosses 0) |
| `A_post - B_post` | Unit R | `[0.0, 0.0, 0.0, +0.3333, 0.0]` | `+0.0667` | `0.1491` | `±0.1851` | **No** (crosses 0) |
| `A_post - C_post` | Unit P | `[+0.8123, +0.4000, +0.5186, -0.1667, +0.0505]` | `+0.3229` | `0.3865` | `±0.4799` | **No** (crosses 0) |
| `A_post - C_post` | Unit R | `[+0.7000, +1.0000, 0.0, +0.1667, +0.1111]` | `+0.3956` | `0.4324` | `±0.5368` | **No** (crosses 0) |
| `B_post - C_post` | Unit P | `[+0.1664, +0.1429, +0.2155, +0.0714, +0.7778]` | `+0.2748` | `0.2859` | `±0.3550` | **No** (sign test $p=0.0625$) |
| `B_post - C_post` | Unit R | `[+0.7000, +1.0000, 0.0, -0.1666, +0.1111]` | `+0.3289` | `0.4973` | `±0.6175` | **No** (crosses 0) |

([MEASURED: docs/review/scratch/phase3_results.json]). Every pairwise comparison among A, B, and C has a `95%` paired t-CI crossing `0` at `n = 5`—making all pairwise differences formally undecidable without a larger benchmark.

---

## Part B: Oracle Ceilings & Deterministic Sentence-Unit Rankers (Phase 3 Core)

### 4. Oracle Recall Ceilings Across Candidate Pools

| Pool | `qa_01` (Units / uR) | `qa_02` (Units / uR) | `qa_03` (Units / uR) | `qa_06` (Units / uR) | `qa_10` (Units / uR) | Macro Unit R | Macro Span R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `top-5` (`40`–`70` units) | `63` / `1.0000` | `70` / `1.0000` | `60` / `1.0000` | `58` / `1.0000` | `40` / `0.5556` | **`0.9111`** | **`0.9249`** |
| `top-10` (`102`–`134` units) | `124` / `1.0000` | `134` / `1.0000` | `117` / `1.0000` | `119` / `1.0000` | `102` / `1.0000` | **`1.0000`** | **`0.9910`** |
| `all-26` (`339` units) | `339` / `1.0000` | `339` / `1.0000` | `339` / `1.0000` | `339` / `1.0000` | `339` / `1.0000` | **`1.0000`** | **`0.9910`** |

([MEASURED: docs/review/scratch/phase3_results.json]). Moving from `top-5` to `top-10` (or using chunk-level `Hybrid RRF` at `top-5`) raises the recall ceiling from `0.9111` to `1.0000`.

### 5. Deterministic Sentence-Unit Rankers (`k = 5, 10, 15` and Matched Size `N_A`)

| Pool | Ranker | `k=5` (uP / uR / sR) | `k=10` (uP / uR / sR) | `k=15` (uP / uR / sR) | Matched-`A` (`N_A=[11,5,6,18,11]`) (uP / uR / sP / sR) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `5` | `BM25` | `0.3600 / 0.3200 / 0.3589` | `0.2600 / 0.4933 / 0.5867` | `0.2133 / 0.5667 / 0.6607` | `0.2713 / 0.3933 / 0.2422 / 0.4426` |
| `5` | `BGE_bare` | `0.2800 / 0.2400 / 0.2054` | `0.2200 / 0.4267 / 0.4788` | `0.2000 / 0.5467 / 0.5705` | `0.2046 / 0.3267 / 0.1517 / 0.3326` |
| `5` | `BGE_prefix` | `0.4400 / 0.4267 / 0.3676` | `0.3400 / 0.5778 / 0.5205` | `0.2667 / 0.6511 / 0.6446` | **`0.3507 / 0.5444 / 0.2469 / 0.5451`** |
| `5` | `RRF_prefix` | `0.4000 / 0.4067 / 0.4408` | `0.2800 / 0.5133 / 0.5877` | `0.2533 / 0.6289 / 0.6922` | `0.2961 / 0.4800 / 0.2433 / 0.5130` |
| `10` | `BGE_prefix` | `0.4000 / 0.3933 / 0.3513` | `0.3200 / 0.5445 / 0.5021` | `0.2667 / 0.6400 / 0.5879` | `0.3396 / 0.5111 / 0.2299 / 0.4643` |
| `10` | `RRF_prefix` | `0.4000 / 0.3956 / 0.3841` | `0.3000 / 0.5222 / 0.5425` | `0.2667 / 0.6511 / 0.6919` | `0.3325 / 0.5222 / 0.2587 / 0.5425` |
| `26` | `BM25` | `0.3200 / 0.2867 / 0.2812` | `0.2400 / 0.3822 / 0.3852` | `0.2133 / 0.5555 / 0.6299` | `0.2561 / 0.3822 / 0.1991 / 0.3852` |
| `26` | `BGE_bare` | `0.3200 / 0.2622 / 0.2295` | `0.2200 / 0.4155 / 0.4221` | `0.1467 / 0.4155 / 0.4221` | `0.2006 / 0.2822 / 0.1282 / 0.2596` |
| `26` | `BGE_prefix` | `0.4000 / 0.3933 / 0.3513` | `0.3200 / 0.5445 / 0.5021` | `0.2667 / 0.6400 / 0.5879` | `0.3396 / 0.5111 / 0.2299 / 0.4643` |
| `26` | `RRF_prefix` | `0.4400 / 0.4289 / 0.4219` | `0.3000 / 0.5222 / 0.5425` | `0.2400 / 0.5955 / 0.6091` | `0.3325 / 0.5222 / 0.2640 / 0.5425` |
| **Ref** | **Approach A** | — | — | — | **`0.5164 / 0.8000 / 0.4514 / 0.7456`** |

([MEASURED: docs/review/scratch/phase3_results.json]). **Key result:** Even the best deterministic flat sentence ranker (`pool=5 BGE_prefix`, `uR=0.5444`) trails Approach A (`uR=0.8000`) by `25.6` percentage points at matched output size.

### 6. Why Sentence Rankers Fail (Pool=26, Matched-`A` Misses & `min_k_full`)

- **`qa_01` (`10` gold units, `N_A=11`):** `min_k_full = 52` (`BM25`) to `221` (`BGE_bare`). Short contextual sentences like `chunk_5::S5..S7` (feed-forward sublayer, residual connections) and `S12` (masking) lack `"encoder"/"decoder"/"architecture"` keywords, so flat sentence rankers miss `5`–`7` units.
- **`qa_02` (`2` gold units, `N_A=5`):** `BM25` (`min_k=12`), `BGE_bare` (`min_k=7`), and `RRF_bare` (`min_k=9`) miss `chunk_6::S13` (`"We suspect that for large values of dk..."`) because `"1/√dk"` is in `S14` (`S13` only explains softmax saturation). **`BGE_prefix` (`min_k=4`) and `RRF_prefix` (`min_k=3`) achieve `1.0000` recall** because `Next:` injects `S14`!
- **`qa_03` (`6` gold units across `chunk_6, chunk_7`, `N_A=6`):** `min_k_full = 34` (`BGE_prefix`) to `226` (`BM25`). Every ranker misses `chunk_6::S15, S16` (which contain the `dk, dv` linear projection sentence, truncated mid-sentence at the `chunk_6` boundary).
- **`qa_06` (`6` gold units, `N_A=18`):** `BGE_bare` gets **`0.0000` recall** (`min_k=236`)! Multi-target query (`datasets` + `optimizer` + `LR schedule`): `chunk_12::S2..S4` (WMT datasets) and `chunk_12::S14` (`"We used warmup_steps = 4000."`) are drowned out by `14`–`18` other training/BLEU sentences (`min_k_full = 120`–`273`).
- **`qa_10` (`9` gold units across Figs 3, 4, 5, `N_A=11`):** `min_k_full = 119` (`BGE_prefix`) to `223` (`BM25`). Multi-target figure query: Figure 4 (`chunk_24::S1..S4`) and `chunk_23::S2` (`"Many of the attention heads attend..."`) are starved by Figure 5 (`chunk_25`) and other `"attention"` sentences.

---

## Part C: Comparison of 8 Architecture Options

All expectations marked `[HYPOTHESIS]` unless `[MEASURED]`.

| # | Architecture | Expected P / R | Compute / GPU / RAM | Context-Loss Risk | Technical-Paper Fit | Complexity |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Chunk dense + Qwen selection (current `debug/`) | `P=0.516, R=0.800` `[MEASURED: Cond A]` | `1` BGE query + `1` Qwen call (`~2.5GB` VRAM) | Low (chunk context kept), but `top-5` misses `chunk_24` | Moderate; 3B selection unstable | Medium |
| 2 | Chunk hybrid RRF + Qwen selection | `R` ceiling `1.000` at `top-5` `[MEASURED]`; `P≈0.50` `[HYPOTHESIS]` | Negl. BM25 CPU + `1` Qwen call | Low (same chunk context) | Better retrieval recall; still bottlenecked by 3B selector `[HYPOTHESIS]` | Low-Med |
| 3 | Sentence-level dense (`BGE_bare` / `BGE_prefix`) | Bare: `P=0.201, R=0.282`; Prefix: `P=0.340, R=0.511` (`pool=26`, matched `N_A`) `[MEASURED]` | `~0.1s` CPU/GPU, `<0.5GB` VRAM; **no Qwen selection** | **High** if bare (`qa_06=0.0`); mitigated by prefix | Poor alone for multi-sentence blocks `[MEASURED]` | Low |
| 4 | Sentence-level BM25 | `P=0.256, R=0.382` (`pool=26`, matched `N_A`) `[MEASURED]` | `<10ms` CPU, `0` GPU | **High** (misses `"warmup_steps"` / `"dk"` without `"schedule"`) | Poor alone; good lexical signal | Low |
| 5 | Sentence-level hybrid RRF (`RRF_prefix`) | `P=0.333, R=0.522` (`pool=26`, matched `N_A`) `[MEASURED]` | `<0.1s`, `<0.5GB` VRAM | Medium (prefix helps `qa_02`, still misses `qa_06` multi-part) | Insufficient as flat top-k `[MEASURED]` | Low |
| 6 | Chunk retrieval → sentence-level reranking | Similar to `pool=5/10` `RRF_prefix` (`uR=0.51–0.52` flat; higher if parent-grouped `[HYPOTHESIS]`) | `<0.2s`, `<0.5GB` VRAM | Medium unless expanded within parent paragraph | Good first stage if paired with paragraph grouping `[HYPOTHESIS]` | Low-Med |
| 7 | Cross-encoder reranker (`BAAI/bge-reranker-base` `~1.1GB` FP16 / `ms-marco-MiniLM-L-6-v2` `~90MB`) | Chunk `R@5=1.0, MRR=0.642` on `gold_queries` `[MEASURED: experiment_results_baseline.json]`; higher unit P/R `[HYPOTHESIS]` | `0.1–1.1GB` VRAM; `~50–250ms` for 20–40 pairs on RTX 4050 `[HYPOTHESIS]` | Low if scoring `(query, prefixed_unit)` or `(query, paragraph)` `[HYPOTHESIS]` | **Strong** for fine-grained technical relevance without generative drift `[HYPOTHESIS]` | Low-Med |
| 8 | Deterministic requirement-aware retrieval (regex `Figure/Table/Section N`, clause split + per-clause RRF/CE) | Fixes `qa_10` Fig. 3/4/5 & `qa_06` multi-clause starvation `[HYPOTHESIS]` | `<0.2s` CPU/GPU, `0` LLM calls | Low when combined with parent-paragraph expansion `[HYPOTHESIS]` | **High** for multi-target & figure/table queries `[HYPOTHESIS]` | Medium |

### Key Design Questions Addressed
1. **Candidate pool size vs. recall ceiling:** At `26` chunks (`339` units), `top-5` dense caps recall at `0.9111`, whereas `top-10` dense or `top-5` chunk RRF reaches `1.0000` `[MEASURED]`. For a `~10`–`50` paper corpus, scoring `top-10`–`15` chunks (`~120`–`200` units) or `~100` pre-filtered units via a cross-encoder is both feasible on 6 GB VRAM and avoids `top-5` truncation `[HYPOTHESIS]`.
2. **Score-threshold / score-gap cutoffs vs. fixed top-k:** Fixed `k` over-selects on focused queries (`qa_02` needs `2` units, `N_A=5`) and under-selects on broad queries (`qa_01` needs `10` units) `[MEASURED]`. Score-gap / normalized-threshold cutoffs (capped by a `[min_k, max_k]` budget) adapt output size to query complexity `[HYPOTHESIS]`.
3. **Parent-document / small-to-big retrieval:** Flat sentence ranking fails because gold evidence in technical papers consists of `2`–`10`-sentence explanatory blocks `[MEASURED]`. Indexing **prefixed units** (or **paragraphs** `<= 250` tokens) for precision retrieval and returning the **parent paragraph / block** eliminates both BGE `512`-token truncation and context-loss misses `[HYPOTHESIS]`.
4. **Contextual prefix before embedding:** Measured `BGE_prefix` nearly doubles matched-size unit recall over `BGE_bare` (`0.5111` vs `0.2822` at `pool=26`, `[MEASURED]`), proving contextual prefixes (`Section + Prev + Unit + Next`) are essential for sentence-level embeddings.
