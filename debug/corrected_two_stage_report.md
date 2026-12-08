# Task 16 — Corrected Two-Stage Selection Experiment Report

**Artifacts:**
- Script: [`debug/corrected_two_stage_experiment.py`](file:///W:/Synapse/debug/corrected_two_stage_experiment.py)
- Raw & Evaluated Results: [`debug/corrected_two_stage_results.json`](file:///W:/Synapse/debug/corrected_two_stage_results.json)
- Live Ollama Calls Executed: **10** (5 Stage-1 calls + 5 Stage-2 calls on `qwen2.5:3b`, `seed=42`)

---

## 1. Fixes Applied from Task 15
1. **Disjoint Identifier Namespaces:** Stage 1 used `CHUNK_01..CHUNK_05` with zero sentence-unit IDs exposed; Stage 2 used `UNIT_001..UNIT_NNN` strictly over Stage-1 retained chunks. Result: **0 unknown chunk IDs** and **0 unknown unit IDs** across all 10 calls.
2. **Stage-2 Completeness Prompt:** Replaced *"MINIMUM set"* with explicit instructions to select all sentences needed for complete support of each requirement, eliminating `qa_01`'s 1-unit collapse (`E1.S2` only → full coverage, though at the cost of over-selection on `qa_01`/`qa_02`).

---

## 2. Per-Question Evaluation (Stage 1, Stage 2 Conditional, End-to-End)

| Question | Stage-1 Gate (`P / R / retained`) | Stage-2 Conditional (`P / R`) | End-to-End Raw (`P / R / irr`) | End-to-End +Win1 (`P / R / irr`) | Fact Cov (Raw → +Win1) | Unknown IDs (S1 / S2) |
|---|---|---|---|---|---|---|
| **`qa_01`** | `0.500 / 1.000` (`chunk_5, chunk_7`) | `0.263 / 1.000` (`38` units) | `0.263 / 1.000 / 0.737` | `0.263 / 1.000 / 0.737` (`+0`) | **5/5 → 5/5** | `0 / 0` |
| **`qa_02`** | **`1.000 / 1.000`** (`chunk_6`) | `0.143 / 1.000` (`14` units) | `0.143 / 1.000 / 0.857` | `0.143 / 1.000 / 0.857` (`+0`) | **3/3 → 3/3** | `0 / 0` |
| **`qa_03`** | **`1.000 / 1.000`** (`chunk_7, chunk_6`) | `0.667 / 0.667` (`6` units) | `0.667 / 0.667 / 0.333` | `0.364 / 0.667 / 0.636` (`+5`) | **2.5/3 → 2.5/3** | `0 / 0` |
| **`qa_06`** | `0.500 / 1.000` (`chunk_12, chunk_14`) | `0.667 / 0.333` (`3` units) | `0.667 / 0.333 / 0.333` | `0.571 / 0.667 / 0.429` (`+4`) | **1.5/3 → 2.5/3** | `0 / 0` |
| **`qa_10`** | `1.000 / 0.333` (`chunk_25` only) | **`1.000 / 0.667`** (`2` units) | **`1.000 / 0.400 / 0.000`** | **`1.000 / 0.600 / 0.000`** (`+1`) | **1/3 → 1/3** *(Fig 5)* | `0 / 0` |

*(Exact source integrity `doc[start:end] == text`, metadata preservation, subsection safety, and Figure 5 attribution held `100%` across all questions.)*

---

## 3. Detailed Findings by Requirement

1. **Stage-1 Chunk Gate (`Mean P = 0.800`, `Mean R = 0.867`):**
   - Successfully rejected `chunk_13` (regularization distractor) in `qa_06` and all `why_self_attention` distractors (`chunk_10`, `chunk_11`) in `qa_10`.
   - **Remaining Stage-1 miss:** In `qa_10`, Stage 1 failed to retain `CHUNK_02` (`chunk_23`, Figure 3), and did not explicitly mark Figure 3 or Figure 4 as `not_found_in_candidates` (instead grouping Figures 3, 4, 5 into `R1="found"` via `CHUNK_01` alone).
   - In `qa_03`, Stage 1 retained **both** gold chunks (`chunk_7` and `chunk_6`), achieving `P=1.000, R=1.000`.

2. **Stage-2 Conditional vs. End-to-End Performance:**
   - **Over-selection under "select ALL" (`qa_01`, `qa_02`):** When `qa_01` and `qa_02` had a single coarse requirement `R1`, `qwen2.5:3b` selected almost every unit in the retained chunk(s) (`38` units on `qa_01`, `14` units on `qa_02`), achieving `1.000` recall at low precision (`0.263`, `0.143`).
   - **Under-selection on single-requirement multi-part `qa_06`:** Stage 1 merged datasets/optimizer/LR into a single `R1`, and Stage 2 picked only 3 units (`E4.S2`, `E4.S9`, `E4.S12`), missing EN-FR dataset (`E4.S4`) and LR warmup (`E4.S13`, `E4.S14`)—partially recovered by window-1 expansion (`R: 0.333 → 0.667`).
   - **High-precision filtering on `qa_10`:** Unlike single-stage selection (which picked 4 off-topic `why_self_attention` units, amplified to 8 after expansion), the corrected two-stage pipeline achieved **`1.000` precision (`0` irrelevant units)** on `qa_10` and properly preserved **Figure 5** attribution on `E1.S1`–`E1.S3`.
   - **Unavailable / Unselected requirements:** In `qa_10`, `chunk_24` (Figure 4) was unavailable in `top_k=5`, and `chunk_23` (Figure 3) was retrieved but rejected by Stage 1; in `qa_03`, `chunk_6` (`E4`) was retained by Stage 1 but ignored by Stage 2 (which selected only from `chunk_7`).

---

## 4. Overall Assessment
Disjoint namespaces (`CHUNK_01..05` → `UNIT_001..`) **completely eliminated** ID-type confusion (`0` unknown IDs across all 10 calls) and enabled Stage 1 to filter out the off-topic distractors that hurt `qa_06` (`E2`) and `qa_10` (`E4`/`E5`). However, with `qwen2.5:3b`, Stage-2 precision vs. recall remains sensitive to whether Stage 1 decomposes multi-part questions into granular sub-requirements (`qa_03` had balanced `P=0.667, R=0.667`) versus a single broad `R1` (`qa_01`/`qa_02` over-selected 14–38 units; `qa_06` under-selected 3 units).
