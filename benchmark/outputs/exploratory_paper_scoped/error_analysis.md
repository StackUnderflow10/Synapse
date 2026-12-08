# Exploratory Paper-Scoped RAG Retrieval Failure Analysis

> **Scope Notice:** This analysis investigates the **5 answerable questions** that `hybrid_rrf` failed to retrieve completely within `@8` in the **exploratory paper-scoped experiment** ([gate1_results.json](file:///w:/Synapse/benchmark/outputs/exploratory_paper_scoped/gate1_results.json)). It is an error-analysis diagnostic only; no retrieval algorithms, parameters, or official Gate 1 results were modified, and no official Gate 1 PASS/FAIL status is reported here.

---

## 1. Executive Summary

In the exploratory paper-scoped run (`5` papers, `170` total chunks, `60` questions: `50` answerable, `10` unanswerable), `hybrid_rrf` achieved `0.9000` All-Gold Recall`@8` (`45/50` answerable questions), missing **5 questions**:
- **3 of 5** (`2111.08647_q05`, `2111.08647_q07`, `2212.10535_q04`) were **already retrieved by BM25 at `@1` or `@3`**, but **Dense** ranked a required gold chunk near the bottom of its paper (`19/26`, `24/26`, and `42/51`), causing unweighted RRF (`k_rrf = 60`) to demote the gold chunk to Hybrid ranks `9`, `11`, and `12`.
- **2 of 5** (`2111.08647_q06` and `2212.10535_q03`) struggled in **both** Dense and BM25 due to a combination of **oversized multi-topic chunks** (`502` words mixing tables, prose, and subsections) and **lexical/terminological mismatch** (`"runs"` vs. `"times"`; `"equation"`/`"worked"`/`"apple"` vs. `"Rationale"`/`"apples"`).
- Across both papers, **missing subsection boundaries** in `SectionParser`, **bilingual/table/equation noise inside 323–502 word chunks**, and **references/appendix chunks competing in top-8** amplified retrieval errors.

---

## 2. Verified List of the Five Hybrid RRF @8 Failures

Verified directly from `evaluation.hybrid_rrf.per_question` in [gate1_results.json](file:///w:/Synapse/benchmark/outputs/exploratory_paper_scoped/gate1_results.json):

| Question ID | Paper | Type | First-Gold Rank (H) | All-Gold Rank (H) | Dense All-Gold | BM25 All-Gold |
|---|---|---|---:|---:|---:|---:|
| `2111.08647_q05` | `2111.08647` (DataCLUE) | `equation` | 9 | 9 | 19 | 1 |
| `2111.08647_q06` | `2111.08647` (DataCLUE) | `numeric_fact` | 1 | 11 | 9 | 13 |
| `2111.08647_q07` | `2111.08647` (DataCLUE) | `multi_target` | 1 | 11 | 24 | 2 |
| `2212.10535_q03` | `2212.10535` (Math Survey) | `table_specific` | 45 | 45 | 50 | 33 |
| `2212.10535_q04` | `2212.10535` (Math Survey) | `figure_specific` | 12 | 12 | 42 | 1 |

*(Cross-reference: in `benchmark/outputs/gate1_official/gate1_results.json`, all five questions also failed `hybrid_rrf@8`, with global Hybrid all-gold ranks of `19`, `17`, `39`, `128`, and `20` respectively.)*

---

## 3. Detailed Per-Question Analysis

### 3.1 `2111.08647_q05` (`equation`, DataCLUE)

- **Question:** *In Equation (1) of Section 4.1, what exact formula (including sign and summation index limits) is used to compute $e_x$ for ranking potentially mislabeled training samples?*
- **Gold Evidence & Mapping:**
  - `gold_direct` (`[12492:12522]`, `related_work` p.4): `ex = k X i=0 pi x log pi x (1)` -> `['2111.08647_chunk_10']` (`exact_normalized`)
  - `gold_supporting` (`[12523:12593]`, `related_work` p.4): `where pi x is the predict probability for sample x belongs to class i.` -> `['2111.08647_chunk_10']` (`exact_normalized`)
  - Both spans map to the same single chunk (`2111.08647_chunk_10`). No mapping anomalies.

| Gold span | Candidate chunk IDs | Dense best rank | BM25 best rank | Hybrid best rank |
|---|---|---:|---:|---:|
| `gold_direct` `[12492:12522]` | `2111.08647_chunk_10` | 19 | 1 | 9 |
| `gold_supporting` `[12523:12593]` | `2111.08647_chunk_10` | 19 | 1 | 9 |

- **Cutoff Satisfaction (`all_gold_hit`):** `@1`: BM25 only | `@3`: BM25 only | `@5`: BM25 only | `@8`: BM25 only | `@10`: BM25 & Hybrid RRF (`False` for Dense).
- **RRF Fusion Analysis (`k_rrf = 60`):**
  - `2111.08647_chunk_10`: `D=19` (`1/79 = 0.012658`) + `B=1` (`1/61 = 0.016393`) = **`0.029052`** -> **Hybrid rank 9** (missed `@8` by `0.000222` behind `TOP-8` `chunk_14` at `0.029274`).
  - **Top competing chunks:**
    - `TOP-1` `chunk_9` (`D=3, B=2`, `0.032002`): Section 3.5 & Section 4 intro (relevant context, does not contain Eq. 1).
    - `TOP-2` `chunk_8` (`D=6, B=3`, `0.031025`): Table 1 & noisy dataset description (lexically similar `"noisy"`, `"mislabeled"`).
    - `TOP-3` `chunk_11` (`D=1, B=9`, `0.030886`): Section 5.1 Implementation Details (Dense #1, discusses baseline pipeline).
    - `TOP-7` `chunk_24` (`sec=references, p=10`, `D=9, B=7`, `0.029418`): Appendix A.1 (`Model Integration Detection: Label Correction Using Cross Validation...`) mislabeled as `references` — lexically/semantically similar to Section 4.1 (`"cross validation"`, `"wrong label"`).
- **Chunk Content & Extraction Findings:** `2111.08647_chunk_10` (`323` words, labeled `Section: related_work`) begins with ~120 tokens of bilingual Chinese/English e-commerce examples from Table 2, then has mangled PDF math (`ex = k X i=0 pi x log pi x (1)` instead of $e_x = \sum_{i=0}^k p_{ix} \log p_{ix}$), followed by Sections `4.2` and `4.3`.
- **Classification:**
  - **Primary:** **1. Dense semantic retrieval weakness** (`D=19/26` on mangled math notation + bilingual Table 2 noise).
  - **Secondary:** **3. RRF fusion/ranking weakness** (`D=19` drags `B=1` to `H=9`); **4. Chunk boundary / oversized-chunk problem** (`chunk_10` mixes Table 2, 4.1, 4.2, and 4.3).

---

### 3.2 `2111.08647_q06` (`numeric_fact`, DataCLUE)

- **Question:** *What fixed model architecture and training hyperparameters (`seq_len`, `epoch`, `batch`, `lr`, and number of runs) are used for the DataCLUE baseline experiments?*
- **Gold Evidence & Mapping:**
  - `gold_direct` 1 (`[14265:14369]`, `experiments` p.4): `RoBERTa-3L-wwm` -> `['2111.08647_chunk_11']`
  - `gold_direct` 2 (`[14506:14616]`, `experiments` p.4): `seq_len=32, epoch=15, batch=64, lr=2e-5` -> `['2111.08647_chunk_11']`
  - `gold_direct` 3 (`[14973:15039]`, `experiments` p.5): `We run all the experiments 5 times and report the average results.` -> `['2111.08647_chunk_12']`
  - Requires **2 distinct chunks** (`chunk_11` and `chunk_12`).

| Gold span | Candidate chunk IDs | Dense best rank | BM25 best rank | Hybrid best rank |
|---|---|---:|---:|---:|
| `gold_direct` 1 `[14265:14369]` | `2111.08647_chunk_11` | 1 | 1 | 1 |
| `gold_direct` 2 `[14506:14616]` | `2111.08647_chunk_11` | 1 | 1 | 1 |
| `gold_direct` 3 `[14973:15039]` | `2111.08647_chunk_12` | 9 | 13 | 11 |

- **Cutoff Satisfaction (`all_gold_hit`):** `@1`: None | `@3`: None | `@5`: None | `@8`: None | `@10`: Dense only (`chunk_12` at `D=9`).
- **RRF Fusion Analysis (`k_rrf = 60`):**
  - `chunk_11` (p.4): `D=1` (`0.016393`) + `B=1` (`0.016393`) = `0.032787` -> **`H=1`**.
  - `chunk_12` (p.5): `D=9` (`0.014493`) + `B=13` (`0.013699`) = **`0.028191`** -> **`H=11`** (behind `TOP-8` `chunk_8` at `0.029040`).
  - **Top competing chunks:** `TOP-2` `chunk_9` (`D=3, B=8`), `TOP-3` `chunk_24` (`sec=references, p=10`, Appendix A.1, `D=7, B=4`), `TOP-4` `chunk_14` (`sec=experiments, p=6`, `D=5, B=6`), `TOP-5` `chunk_4` (`D=2, B=11`), `TOP-6` `chunk_3` (`D=4, B=9`), `TOP-7` `chunk_18` (`D=14, B=3`), `TOP-8` `chunk_8` (`D=6, B=12`).
- **Chunk Content & Extraction Findings:** `2111.08647_chunk_12` is a **502-word** chunk containing `5.2 Experiment Results` (where the 12-word `"5 times"` sentence appears at the very top), followed by **Tables 3, 4, 5, and 6** and Sections `5.2.1` and `5.2.2`. The query asks for `"number of runs"`, whereas `chunk_12` says `"5 times"` (zero lexical overlap for `"runs"`), and the dense embedding is dominated by hyperparameter ablation prose and table numbers.
- **Classification:**
  - **Primary:** **8. Multiple-span evidence aggregation difficulty** combined with **4. Chunk boundary / oversized-chunk problem** (experimental setup is split across `chunk_11` [p.4] and the 502-word table-heavy `chunk_12` [p.5]).
  - **Secondary:** **2. BM25 lexical retrieval weakness** (`"runs"` vs. `"times"`).

---

### 3.3 `2111.08647_q07` (`multi_target`, DataCLUE)

- **Question:** *What are the three data-centric baseline categories evaluated in DataCLUE, and which component of the data does each target?*
- **Gold Evidence & Mapping:**
  - `gold_direct` 1 (`[10744:10820]`, `related_work` p.3): `4.1 Mislabeled Deletion (y)...` -> `['2111.08647_chunk_9']`
  - `gold_direct` 2 (`[12690:12757]`, `related_work` p.4): `4.2 Data Augmentation (x)...` -> `['2111.08647_chunk_10']`
  - `gold_direct` 3 (`[13142:13230]`, `related_work` p.4): `4.3 Definition Augmentation (metadata)...` -> `['2111.08647_chunk_10']`
  - Requires **2 distinct chunks** (`chunk_9` and `chunk_10`).

| Gold span | Candidate chunk IDs | Dense best rank | BM25 best rank | Hybrid best rank |
|---|---|---:|---:|---:|
| `gold_direct` 1 `[10744:10820]` | `2111.08647_chunk_9` | 4 | 1 | 1 |
| `gold_direct` 2 `[12690:12757]` | `2111.08647_chunk_10` | 24 | 2 | 11 |
| `gold_direct` 3 `[13142:13230]` | `2111.08647_chunk_10` | 24 | 2 | 11 |

- **Cutoff Satisfaction (`all_gold_hit`):** `@1`: None | `@3`: BM25 only | `@5`: BM25 only | `@8`: BM25 only | `@10`: BM25 only.
- **RRF Fusion Analysis (`k_rrf = 60`):**
  - `chunk_9`: `D=4` (`0.015625`) + `B=1` (`0.016393`) = `0.032018` -> **`H=1`**.
  - `chunk_10`: `D=24` (`0.011905`) + `B=2` (`0.016129`) = **`0.028034`** -> **`H=11`** (behind `TOP-8` `chunk_20` at `0.028543`).
  - **Top competing chunks:** `TOP-2` `chunk_4` (`D=3, B=4`, mentions `"three simple baselines"` in Introduction), `TOP-3` `chunk_3` (`D=1, B=8`, Introduction/Figure 1), `TOP-4` `chunk_11` (`D=7, B=3`, Section 5.1), `TOP-5` `chunk_21` (`D=2, B=10`, Conclusion).
- **Chunk Content & Extraction Findings:** `2111.08647_chunk_10` (`323` words) opens with bilingual Chinese/English Table 2 examples and the entropy equation before reaching `4.2` and `4.3`. This non-prose prefix severely degrades Dense similarity (`D=24/26`), even though BM25 ranks it `#2`!
- **Classification:**
  - **Primary:** **1. Dense semantic retrieval weakness** (`D=24/26` on `chunk_10` due to Table 2 bilingual prefix + equation).
  - **Secondary:** **4. Chunk boundary / oversized-chunk problem** (`4.1` in `chunk_9`, `4.2`/`4.3` in `chunk_10` under `related_work`); **3. RRF fusion/ranking weakness** (`D=24` overrides `B=2`).

---

### 3.4 `2212.10535_q03` (`table_specific`, Math Reasoning Survey)

- **Question:** *What equation does the worked apple example use, and what numerical answer does it produce?*
- **Gold Evidence & Mapping:**
  - `gold_direct` (`[7519:7641]`, `methods` p.2): `Question: Bod has 2 apples and David has 5 apples. How many apples do they have in total? Rationale: x = 2 + 5 Solution: 7` -> `['2212.10535_chunk_4']`
  - `gold_supporting` (`[7642:7679]`, `methods` p.2): `Table 1: A typical math word problem.` -> `['2212.10535_chunk_4']`
  - Both spans map to `2212.10535_chunk_4`.

| Gold span | Candidate chunk IDs | Dense best rank | BM25 best rank | Hybrid best rank |
|---|---|---:|---:|---:|
| `gold_direct` `[7519:7641]` | `2212.10535_chunk_4` | 50 | 33 | 45 |
| `gold_supporting` `[7642:7679]` | `2212.10535_chunk_4` | 50 | 33 | 45 |

- **Cutoff Satisfaction (`all_gold_hit`):** `@1`..`@10`: `False` for all three arms.
- **RRF Fusion Analysis (`k_rrf = 60`):**
  - `2212.10535_chunk_4`: `D=50` (`0.009091`) + `B=33` (`0.010753`) = **`0.019844`** -> **`H=45`** (out of 51 chunks).
  - **Top competing chunks:** `TOP-1` `chunk_46` (`sec=references, p=23`, `D=6, B=3`, discusses FinQA/NumGLUE/Lila), `TOP-2` `chunk_6` (`D=5, B=9`, Section 3.3 equation ASTs — hits `"equation"`), `TOP-3` `chunk_32` (`sec=references, p=16`, `D=2, B=13`, bibliography entries), `TOP-8` `chunk_30` (`sec=references, p=15`, `D=14, B=10`).
- **Chunk Content & Extraction Findings:** `2212.10535_chunk_4` is a **502-word** chunk mixing Figure 1's entire taxonomy list, the end of Section 1, Section 2's MWP intro, **Table 1** (only ~25 words), Theorem Proving, and Geometry Problem Solving. Neither `"equation"`, `"worked"`, `"apple"` (singular vs. `"apples"`), nor `"numerical answer"` appears in Table 1 (`"Rationale"`, `"Solution"`), causing both Dense (`50/51`) and unstemmed BM25 (`33/51`) to fail.
- **Classification:**
  - **Primary:** **2. BM25 lexical retrieval weakness** & **1. Dense semantic retrieval weakness** (vocabulary/morphology mismatch `"apple"`/`"equation"`/`"numerical answer"` vs. `"apples"`/`"Rationale"`/`"Solution"`).
  - **Secondary:** **4. Chunk boundary / oversized-chunk problem** (25-word Table 1 buried in a 502-word multi-topic chunk); **6. Table-structure loss** (inline flattened table).

---

### 3.5 `2212.10535_q04` (`figure_specific`, Math Reasoning Survey)

- **Question:** *What two input modalities make up a geometry problem solving (GPS) problem as illustrated in Figure 2 and described in Section 2?*
- **Gold Evidence & Mapping:**
  - `gold_direct` (`[8349:8440]`, `methods` p.2): `As shown in Figure 2, a geom- etry problem consists of a textual description and a diagram.` -> `['2212.10535_chunk_4']`
  - `gold_supporting` (`[8441:8609]`, `methods` p.2): `The multimodal inputs describe the entities, attributes, and relationships of geometric elements, and the goal is to find the numeric solu- tion to an unknown variable.` -> `['2212.10535_chunk_4']`
  - Both spans map to `2212.10535_chunk_4`.

| Gold span | Candidate chunk IDs | Dense best rank | BM25 best rank | Hybrid best rank |
|---|---|---:|---:|---:|
| `gold_direct` `[8349:8440]` | `2212.10535_chunk_4` | 42 | 1 | 12 |
| `gold_supporting` `[8441:8609]` | `2212.10535_chunk_4` | 42 | 1 | 12 |

- **Cutoff Satisfaction (`all_gold_hit`):** `@1`..`@10`: BM25 `True` (`@1`), Dense `False`, Hybrid `False`.
- **RRF Fusion Analysis (`k_rrf = 60`):**
  - `2212.10535_chunk_4`: `D=42` (`0.009804`) + `B=1` (`0.016393`) = **`0.026197`** -> **`H=12`**.
  - **Top competing chunks:** `TOP-1` `chunk_44` (`sec=references, p=22`, `D=5, B=3`), `TOP-2` `chunk_5` (`sec=methods, p=3`, `D=3, B=6` — contains `Figure 2: An example of geometry problems.`), `TOP-3` `chunk_2` (`D=7, B=5`, Section 1), `TOP-7` `chunk_22` (`sec=references, p=11`, `D=6, B=15`), `TOP-8` `chunk_42` (`sec=references, p=21`, `D=21, B=2`).
- **Chunk Content & Extraction Findings:** Same 502-word `chunk_4` (`Figure 1` taxonomy + Section 1 + Section 2 + `Table 1` + `Theorem Proving` + `GPS` at the very end), while `Figure 2`'s actual diagram text and caption sit on p.3 in `chunk_5` (`TOP-2`). Additionally, `"geom- etry"` is hyphen-split in `chunk_4`, and Dense ranks `chunk_4` 42nd/51 while ranking `chunk_5` 3rd.
- **Classification:**
  - **Primary:** **1. Dense semantic retrieval weakness** (`D=42/51` despite `B=1`).
  - **Secondary:** **4. Chunk boundary / oversized-chunk problem** (GPS buried at end of 502-word `chunk_4`); **7. Figure/caption relationship loss** (`Figure 2` caption in `chunk_5` separated from `As shown in Figure 2...` in `chunk_4`); **3. RRF fusion/ranking weakness** (`D=42` pulls `B=1` to `H=12`).

---

## 4. Cross-Question Patterns

1. **BM25 succeeds (`@1`–`@3`), Hybrid loses (`@9`–`@12`) — 3 of 5 failures (`q05`, `q07`, `q04`):** In all three, BM25 found the exact gold chunk at rank `1` or `2`, but Dense ranked it in the bottom quartile (`19/26`, `24/26`, `42/51`). Unweighted `k_rrf = 60` RRF cannot preserve a `B=1` hit when Dense assigns `D >= 19` and competing chunks score moderately in both (`D ~ 3–10, B ~ 2–8`).
2. **Both retrievers struggle — 2 of 5 failures (`q06`, `q03`):** Both involve multi-topic `502`-word chunks (`2111.08647_chunk_12`, `2212.10535_chunk_4`) combined with lexical mismatch (`"runs"` vs. `"times"`; `"equation"`/`"apple"` vs. `"Rationale"`/`"apples"`).
3. **Common DataCLUE (`2111.08647`) structural issue:** `SectionParser` missed numbered subsections (`4.1`, `4.2`, `4.3`, `5.2`, `5.2.1`, `5.2.2`), producing `chunk_10` (mixing Table 2 Chinese/English rows, Eq. 1, 4.2, and 4.3) and `chunk_12` (mixing 5.2 setup with Tables 3–6), and mislabeling Appendix A as `references` (`chunk_24`).
4. **Common Survey (`2212.10535`) structural issue:** Both failures target the exact same `502`-word chunk (`2212.10535_chunk_4`), and `references` chunks (`chunk_22, 30, 32, 42, 44, 46` — including Appendix A labeled as `references`) heavily crowded top-8.
5. **Role of RRF:** RRF is not a standalone primary cause; rather, equal-weight rank fusion amplifies Dense failures on equations, tables, and multi-topic chunks by letting weak Dense ranks veto strong BM25 ranks.

---

## 5. Ranked Engineering Recommendations

1. **Section- & Boundary-Aware Chunking (Subsection + Table/Figure Isolation)** *(Addresses: `2111.08647_q05`, `q06`, `q07`; `2212.10535_q03`, `q04`)*
   - *Problem:* `SectionParser` misses numbered subsections (`4.1`, `4.2`, `4.3`, `5.2`) and `PaperChunker` packs up to 502 words across tables, equations, and multiple topics.
   - *Benefit:* Prevents bilingual tables or taxonomy lists from diluting Dense embeddings of adjacent subsections/equations/tables.
   - *Complexity:* Medium | *Trade-offs:* More, smaller chunks; requires re-indexing.
   - *Independent test:* Measure per-paper chunk topic purity and re-run `debug/run_paper_scoped_gate1.py` into a new output directory.

2. **Cross-Encoder Reranking or Weighted Fusion / Score-Aware Calibration** *(Addresses: `2111.08647_q05`, `q07`; `2212.10535_q04`)*
   - *Problem:* Unweighted `k_rrf = 60` demotes `BM25=1/2` hits when Dense ranks them `19–42`.
   - *Benefit:* Preserves high-confidence BM25 matches via a wider candidate pool (`@15`/`@20`) reranked by `bge-reranker-base` (already planned in Gate 2).
   - *Complexity:* Low–Medium | *Trade-offs:* Extra reranker latency; potential recall loss if candidate pool is too narrow.
   - *Independent test:* Evaluate `RRF@20 -> reranker@8` on the paper-scoped split without altering Gate 1 frozen parameters.

3. **References Filtering / Appendix Separation in `SectionParser`** *(Addresses: `2111.08647_q05`, `q06`; `2212.10535_q03`, `q04`)*
   - *Problem:* Bibliography chunks (`sec=references`) and Appendix sections mislabeled as `references` occupy 1–3 of the top-8 slots.
   - *Benefit:* Reduces top-8 competition from non-body bibliography entries while keeping Appendix sections properly labeled.
   - *Complexity:* Low | *Trade-offs:* Must distinguish true `references` from Appendix sections (`Appendix A` / `A Other Implementations`) so Appendix content is not dropped.
   - *Independent test:* Unit test `SectionParser` on `2111.08647` and `2212.10535` PDFs and check top-8 precision.

4. **Table- & Equation-Aware Extraction + Lightweight Lexical Normalization (Hyphenation De-joining & Stemming)** *(Addresses: `2111.08647_q05`, `q06`; `2212.10535_q03`, `q04`)*
   - *Problem:* Inline hyphenations (`geom- etry`, `per- formance`), singular/plural mismatch (`apple`/`apples`), and flattened tables/mangled equations (`ex = k X i=0...`) hurt both BM25 and Dense.
   - *Benefit:* Improves exact-term matching and semantic clarity for tables and equations.
   - *Complexity:* Medium | *Trade-offs:* Modifying `clean_extraction_noise` changes canonical offsets and requires re-verifying benchmark text integrity.
   - *Independent test:* Run A/B retrieval on an isolated index without modifying `benchmark/extracted/`.

---

## 6. Limitations & Unresolved Hypotheses

- **Small sample size (`n = 5`):** Findings from these 5 failures should not be generalized to the full 50-question benchmark without evaluating the 45 passing questions.
- **Unresolved hypothesis:** Whether `2212.10535_q03` (`"worked apple example"` vs. `"Bod has 2 apples... Rationale: x = 2 + 5 Solution: 7"`) can be solved by chunking + table-wrapping alone without query expansion or cross-encoder reranking remains to be tested experimentally.
