# Phase 2: Failure Diagnosis & Quantitative Audit

## 1. Corpus-Wide Evidence Recall (Full 26-Chunk Denominator)

Existing metrics in `debug/selector_precision_audit.json`, `debug/corrected_two_stage_results.json`, and `debug/requirement_aware_selection_results.json` compute `unit_recall_within_retrieved` using only gold units present in the `top_k=5` retrieved chunks. Including `1706.03762_chunk_24` (Figure 4 caption, `4` sentences/units, unretrieved in `top_k=5`) increases `qa_10`'s gold denominator from `5` to `9` units (corpus-wide total = `33` gold units across the `5` questions).

| Question | Full Gold Units | Old Recall (Retrieved) A / B / C | New Recall (Full 26 Chunks) A / B / C | $\Delta$ Recall (New − Old) |
| :--- | :---: | :---: | :---: | :---: |
| `qa_01` | `10` | `1.0000` / `1.0000` / `0.3000` | `1.0000` / `1.0000` / `0.3000` | `0.0000` (all) |
| `qa_02` | `2` | `1.0000` / `1.0000` / `0.0000` | `1.0000` / `1.0000` / `0.0000` | `0.0000` (all) |
| `qa_03` | `6` | `0.6667` / `0.6667` / `0.6667` | `0.6667` / `0.6667` / `0.6667` | `0.0000` (all) |
| `qa_06` | `6` | `1.0000` / `0.6667` / `0.8333` | `1.0000` / `0.6667` / `0.8333` | `0.0000` (all) |
| `qa_10` | `9` | `0.6000` / `0.6000` / `0.4000` | `0.3333` / `0.3333` / `0.2222` | **−0.2667** (A, B) / **−0.1778** (C) |
| **Macro-Avg** | `33` total | `0.8533` / `0.7867` / `0.4400` | **`0.8000` / `0.7333` / `0.4044`** | **−0.0533** (A, B) / **−0.0356** (C) |

([MEASURED: debug/qa_evaluation_draft.json + debug/selector_precision_audit.json + debug/requirement_aware_selection_results.json]). Only `qa_10` changes because `qa_01, qa_02, qa_03, qa_06` already had `100%` of their gold chunks in `top_k=5`.

---

## 2. Measured BGE-Small-en-v1.5 Tokenization & Truncation Audit

- **Configured `max_seq_length`:** `512` (`{'max_seq_length': 512, 'do_lower_case': True}` in the local `BAAI/bge-small-en-v1.5` `sentence_bert_config.json`; `app/retrieval/embeddings.py:9-18` does not override `self.model.max_seq_length`) ([CODE: app/retrieval/embeddings.py:9-18], [MEASURED: local HF cache `sentence_bert_config.json`]).
- **Token counts across all `26` chunks** ([MEASURED: `AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5')` on `debug/stored_chunks_condition_B.json`]):
  - Range: `32` tokens (`chunk_16`, `chunk_19`) to `960` tokens (`chunk_21`).
  - **`6` of `26` chunks (`23.1%`) exceed `512` tokens** and are silently truncated during embedding:

| Chunk ID | Tokens | Words | Chars | Truncation Char Offset | Chars Dropped | Gold Span Affected? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `1706.03762_chunk_6` | `551` | `401` | `2,536` | `2,393` | `143` | No (`qa_02`: `1652..1881`; `qa_03`: `1909..2314`) |
| `1706.03762_chunk_7` | `743` | `502` | `3,096` | `2,092` | `1,004` | No (`qa_03`: `149..338`, `565..680`) |
| `1706.03762_chunk_9` | `516` | `314` | `1,963` | `1,944` | `19` | N/A (not in `qa_01,02,03,06,10` gold) |
| `1706.03762_chunk_15` | `798` | `495` | `2,990` | `1,693` | `1,297` | N/A |
| `1706.03762_chunk_21` | `960` | `431` | `3,236` | `1,739` | `1,497` | N/A (references) |
| `1706.03762_chunk_22` | `929` | `449` | `3,234` | `1,793` | `1,441` | N/A (references) |

- **`qa_10` Figure 4 (`chunk_24`) check:** `chunk_23` (`90` tokens), `chunk_24` (`71` tokens), and `chunk_25` (`63` tokens) are well under `512` tokens ([MEASURED: BGE tokenizer]). None of the `10` gold spans for `qa_01, qa_02, qa_03, qa_06, qa_10` fall in a truncated tail, though up to `46.3%` of `chunk_15, chunk_21, chunk_22` is dropped during embedding.

---

## 3. BM25 / RRF Implementation Audit

- **Production `app/`:** `app/retrieval/hybrid.py` is `0` bytes; no BM25 or RRF exists in `app/`.
- **Experimental `debug/`:** `BM25Okapi` (`rank_bm25`) and RRF (`k_rrf = 60`) WERE implemented and run in `debug/task89_evaluation.py` ([CODE: debug/task89_evaluation.py:203-263]) and `debug/task89_evaluation_original.py` ([CODE: debug/task89_evaluation_original.py:327-432]), evaluated **only on the `10` short queries in `debug/gold_queries.json`** (NOT on `qa_evaluation_draft.json` or any evidence-unit selection pipeline).
- **Recorded results in `debug/experiment_results_condition_B.json`** ([MEASURED: debug/experiment_results_condition_B.json]):
  - `B1_context_baseline` (Dense): `R@1=0.8`, `R@5=0.9`, `R@10=0.9`, `MRR=0.8327`
  - `BM25_context`: `R@1=0.7`, `R@5=0.8`, `R@10=1.0`, `MRR=0.7833`
  - `Hybrid_RRF_context`: `R@1=0.7`, `R@5=0.9`, `R@10=1.0`, `MRR=0.8143`
  - `G_cross_encoder_rerank` (`debug/experiment_results_baseline.json`): `R@1=0.4`, `R@5=1.0`, `R@10=1.0`, `MRR=0.6417`

---

## 4. Qwen Run Determinism & Statistical Power (`n = 5`)

- **Determinism settings:** All `debug/` Qwen scripts pass `LLMService.DEFAULT_OPTIONS = {"temperature": 0.1, "top_p": 0.9, "num_predict": 512, "repeat_penalty": 1.1, "seed": 42}` ([CODE: app/generation/llm.py:10-16]). `num_ctx` is never set (uses Ollama default). Because `temperature = 0.1` (`> 0.0`), runs are not strictly greedy-deterministic.
- **Repeated runs:** Within each evaluated condition (A in `run_post_segmentation_validation.py`, B in `corrected_two_stage_experiment.py`, C in `requirement_aware_selection_experiment.py`), each of the `5` questions was executed **once** (`1` run per question per condition; no multi-seed variance measured). (`qa_01` was also run earlier in `test_extractive_selection.py` with a different prompt/segmentation.)
- **Detectable P/R differences at `n = 5` questions / `10` gold quotes:**
  - At question level (`n = 5`), each question has `20%` weight in macro-averages. Treating per-question P/R as bounded `[0, 1]` random variables with typical `SD ≈ 0.25–0.35`, `SE = SD / sqrt(5) ≈ 0.11–0.16`; a `95%` t-CI (`df = 4`, `t = 2.776`) has half-width **`±0.31 to ±0.44`**.
  - At unit level (`N = 33` corpus gold units, `51..80` selected units), even under an optimistic independent-units binomial model at `p = 0.50`, `SE = sqrt(0.25 / 51) = 0.070` (`95%` CI `±0.14`); accounting for intra-chunk clustering (`DEFF ≈ 2..3`), effective `N_eff ≈ 17..25` gives `95%` CI **`±0.20 to ±0.24`**.
  - **Implication:** The difference between **A** (`P=0.5164, R_corpus=0.8000`) and **B** (`P=0.4682, R_corpus=0.7333`) (`ΔP = -0.0482`, `ΔR = -0.0667`) is **indistinguishable from noise** at `n = 5`. Only large regressions like **C** (`P=0.1934, R_corpus=0.4044`) exceed the `95%` noise floor.

---

## 5. Per-Question Failure Attribution Table (Modes A / B / C / D)

Failure modes: **A** = Retrieval miss (absent from `top_k=5`), **B** = Selection precision (valid IDs from non-gold chunks or irrelevant gold-chunk units), **C** = Selection recall (gold chunk in `top_k=5`, missed units), **D** = Expansion noise (window-1 adds irrelevant neighbors).

| QID | Gold Quotes Structure | Cond A (Single-Stage + Exp) | Cond B (Corrected Two-Stage + Exp) | Cond C (Req-Aware + Exp) |
| :--- | :--- | :--- | :--- | :--- |
| `qa_01` | `1` quote, **multi-sentence (`10` units)** in `chunk_5` | **B:** `E1.S2` (1 irr); **C:** missed `E1.S12` raw (recovered by exp); **D:** `+0` irr | **B:** retained `chunk_8`, selected `38` units (`28` irr); **C:** `0` missed; **D:** expansion noise inside `chunk_8` | **B:** retained `chunk_8, chunk_7`, `28` irr units; **C:** missed `7/10` gold units; **D:** `+9` irr (`E1.S15, E2.*`) |
| `qa_02` | `1` quote, **multi-sentence (`2` units)** in `chunk_6` | **B:** `E1.S5` raw; **C:** missed `E1.S13` raw (recovered by exp); **D:** `+2` irr (`E1.S4, E1.S6`) | **B:** `12` irr (`E1.S1..S12` in `chunk_6`); **C:** `0` missed; **D:** expansion noise | **B:** Stage-2 schema drift (`requirement_id="title"`), `3` irr in `chunk_18`; **C:** missed `2/2` in retained `chunk_6`; **D:** `+1` irr (`E4.S6`) |
| `qa_03` | `3` quotes, **all multi-sentence (`2+2+2 = 6` units)** in `chunk_6, chunk_7`; `chunk_6` quote truncated mid-sentence | **C:** missed `E4.S15, E4.S16` (`chunk_6`), `E1.S3` raw (recovered by exp); **D:** `+2` irr (`E1.S5, E1.S8`) | **B:** `7` irr (`E1.S2, S5, S8, S13..S16`); **C:** missed `E4.S15, E4.S16`; **D:** expansion noise | **B:** `23` irr (`E1.*, E4.*`); **C:** missed `E4.S15, E4.S16`; **D:** `+1` irr (`E1.S2`) |
| `qa_06` | `2` quotes, **both multi-sentence (`3+3 = 6` units)** in `chunk_12`; quote 2 includes `"5.3 Optimizer"` | **B:** `E2.S3..S6` (`chunk_13`), `E4.S5..S11` (`chunk_12` reg/GPU); **D:** `+1` irr (`E2.S2`) | **B:** `3` irr (`E4.S8..S10`); **C:** missed `E4.S4, E4.S14`; **D:** expansion noise | **B:** `5` irr (`E5.S3..S7` in `chunk_14`); **C:** missed `E4.S14` (`R2` marked `not_found`); **D:** `+3` irr (`E5.S3, S5, S7`) |
| `qa_10` | `3` quotes, **all multi-sentence (`2+4+3 = 9` units)** in `chunk_23, chunk_24, chunk_25` | **A:** `chunk_24` (Fig. 4, `4` units) at rank `6`; **B:** `E4.S6..S8, E5.S9`; **C:** missed `E2.S1, E2.S2` (Fig. 3 at rank `2`), `E1.S3` raw; **D:** `+4` irr | **A:** `chunk_24` at rank `6`; **B:** `0` irr; **C:** missed `E2.S1, E2.S2` (Fig. 3); **D:** `+0` irr | **A:** `chunk_24` at rank `6`; **B:** `7` irr (`E5.*` in `chunk_11`); **C:** dropped `chunk_23` (Fig. 3) in Stage 1, missed `E1.S1`; **D:** `+3` irr (`E5.S4, S6, S9`) |

([MEASURED: debug/selector_precision_audit.json + debug/corrected_two_stage_results.json + debug/requirement_aware_selection_results.json]). Note: **10/10** gold quotes span multiple sentences (`2`–`10` units), which creates a systematic annotation artifact: selecting the single sharpest sentence is penalized on recall, while selecting whole paragraphs is rewarded.

---

## 6. Diagnostic Answers

### 1. Ranked Bottlenecks
1. **Primary (High confidence): Generative 3B Evidence Selection (`Failure Modes B & C`).** Across all 3 conditions, even when gold chunks are in `top_k=5`, `qwen2.5:3b` exhibits severe precision/recall instability: `0.4682`–`0.5164` precision in A/B, dropping to `0.1934` precision / `0.4044` corpus recall in C, plus complete misses (`qa_10` Fig. 3 in A/B/C; `qa_02` `chunk_6` in C; `qa_06` `R2` LR schedule in C).
2. **Secondary (High confidence): Coarse Top-`k=5` Chunk Retrieval (`Failure Mode A`).** Dense-only `top_k=5` drops `qa_10` Figure 4 (`chunk_24`, rank `6`), capping maximum achievable corpus recall on `qa_10` at `5/9 = 0.5556` before selection even runs.
3. **Tertiary (Medium-High confidence): Expansion Noise & Chunk Boundary Splits (`Failure Mode D`).** Window-1 expansion recovers isolated misses (`qa_01` `E1.S12`, `qa_02` `E1.S13`, `qa_06` `E4.S4, E4.S13`) but injects `18` irrelevant units in C (`+4` on `qa_10` in A) because it expands blindly around false positives.

### 2. Is a 3B Generative Model the Wrong Tool for Ranking-Style Evidence Selection?
**Yes — supported directly by measured failures:**
- **Schema & ID fragility:** In `qa_02` (Cond C), `qwen2.5:3b` emitted `"requirement_id": "title"` and ignored `chunk_6`; in Task 15 (`two_stage_selection_results.json`), it confused `E#.S#` with chunk IDs; in Task 17 early run (`task-655`), listing 5 chunks triggered a `num_predict=512` JSON repetition loop.
- **Span over-/under-selection:** In `qa_01` and `qa_03` (Cond B/C), the 3B model dumped `21`–`38` contiguous units (`P = 0.095–0.263`), whereas on `qa_10` it completely ignored retrieved Figure 3 (`chunk_23` at rank 2) across all 3 conditions.
- **Hallucinated decomposition:** Asking a 3B model to decompose queries generated off-topic sub-requirements (`qa_02` `R3..R5`, `qa_06` `R5`, `qa_10` `R2, R4`), actively harming downstream selection.

### 3. Is Current Chunking Appropriate for Technical Papers?
**No.** Fixed `500`-word splitting (`app/ingestion/chunker.py:48-67`):
- **Breaks mid-sentence across equations/explanations:** `chunk_6` cuts off at `"yielding dv-dimensional"` followed by footnote `"4To illustrate..."`, while `chunk_7` resumes mid-sentence at `"output values. These are concatenated..."` ([MEASURED: debug/stored_chunks_condition_B.json]).
- **Garbles inline math:** `"q · k = Pdk i=1 qiki"` appears as raw PDF symbol noise in `chunk_6`.
- **Exceeds BGE's `512`-token limit:** `6/26` chunks (`516`–`960` tokens) are truncated by `BAAI/bge-small-en-v1.5`, dropping up to `1,497` chars per chunk (`chunk_21`).

### 4. What Is Conflated in Current Evaluation?
1. **Retrieval vs. Selection:** `unit_recall_within_retrieved` hides `qa_10` Figure 4 (`chunk_24`) retrieval misses inside the selector metric.
2. **Selection vs. Expansion:** Conditions A/B/C are primarily compared *after* window-1 expansion, blending selector errors with expansion recovery/noise.
3. **Evidence Selection vs. Answer Correctness:** `app/evaluation/qa_evaluator.py` evaluates end-to-end chunk-level `ResearchQA` via LLM-as-a-judge, completely disconnected from `debug/` unit-level selection metrics.

### 5. Gold Reliability & Statistical Uncertainty
- Gold quotes are **direct-support** spans, but **all `10/10` quotes are multi-sentence blocks** (`2`–`10` units), which rewards verbose block selection over surgical single-sentence precision.
- At `n = 5` questions, the `95%` CI on macro P/R is `±0.31` to `±0.44`; differences `< 0.25` (such as A vs. B) cannot support architectural decisions.

---

## 7. What to Preserve vs. What to Stop Doing

- **Preserve (do not rewrite):**
  - Lossless character-offset segmentation and byte-for-byte reconstruction (`segment_chunk_structured`, [CODE: debug/test_segmentation_and_attribution.py:97+]).
  - Inline numbered heading separation (`3.2 Attention`, `5.3 Optimizer`) and Figure `N` metadata attribution.
  - Strict citation validation (`Citation` / `QAResponse` in `app/schemas/answer.py`) and zero gold leakage into runtime paths.
- **Stop doing:**
  - **Stop** using `qwen2.5:3b` for multi-stage query decomposition, chunk gating, or ranking-style unit selection.
  - **Stop** evaluating changes on `n = 5` questions with `unit_recall_within_retrieved` as the primary signal.
  - **Stop** chunking at `500` words (`> 512` BGE tokens) without respecting sentence/paragraph/caption boundaries.
