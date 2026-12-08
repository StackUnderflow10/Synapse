# Task 15 — Two-Stage Evidence Selection Experiment Report

**Artifacts:**
- Script: [`debug/two_stage_selection_experiment.py`](file:///W:/Synapse/debug/two_stage_selection_experiment.py)
- Raw & Evaluated Results: [`debug/two_stage_selection_results.json`](file:///W:/Synapse/debug/two_stage_selection_results.json)
- Live Ollama Calls Executed: **10** (2 per question across `qa_01`, `qa_02`, `qa_03`, `qa_06`, `qa_10`, `qwen2.5:3b`, `seed=42`)

---

## Phase 0 — Offline Consistency Check

Verified against [`debug/post_segmentation_validation.json`](file:///W:/Synapse/debug/post_segmentation_validation.json) and [`debug/selector_precision_audit.json`](file:///W:/Synapse/debug/selector_precision_audit.json):
- **`qa_06` selected units (`17` total):** `6` gold-quote hits (`E4.S2–S4`, `E4.S12–S14`) + `4` non-gold `E2` units (`E2.S3–S6`) + `7` gold-chunk non-quote units (`E4.S5–S11`) = `17` (`unit_P = 6/17 = 0.353`, `irr_ratio = 11/17 = 0.647`).
- **Metric denominators:**
  - `stage1_chunk_precision = |retained_chunks ∩ expected_chunks| / |retained_chunks|`
  - `stage1_chunk_recall = |retained_chunks ∩ expected_chunks| / |expected_chunks|`
  - `stage2_unit_precision = |selected_units ∩ gold_units_in_retrieved| / |selected_units|`
  - `stage2_unit_recall_within_retrieved = |selected_units ∩ gold_units_in_retrieved| / |gold_units_in_retrieved|`

---

## Comparison: Single-Stage Baseline vs. Two-Stage Experiment

| Question | Single-Stage A (`P / R / irr`) | Single-Stage B (`P / R / irr`) | Stage-1 Chunk Gate (`P / R / retained`) | Two-Stage S2 (`P / R / irr`) | Two-Stage + Exp (`P / R / irr`) | Unknown IDs (S1 / S2) |
|---|---|---|---|---|---|---|
| **`qa_01`** | `0.900 / 0.900 / 0.100` | `0.909 / 1.000 / 0.091` | **`1.000 / 1.000`** (`['E1']`) | **`0.000 / 0.000 / 1.000`** (`['E1.S2']`) | `0.000 / 0.000 / 1.000` (`+0`) | `0 / 0` |
| **`qa_02`** | `0.500 / 0.500 / 0.500` | `0.400 / 1.000 / 0.600` | **`1.000 / 1.000`** (`['E1']`) | `0.500 / 1.000 / 0.500` (`4` units) | `0.333 / 1.000 / 0.667` (`+2` irr) | `0 / 0` |
| **`qa_03`** | `1.000 / 0.500 / 0.000` | `0.667 / 0.667 / 0.333` | **`0.000 / 0.000`** (`[]`) | `0.000 / 0.000 / 0.000` (`[]`) | `0.000 / 0.000 / 0.000` (`[]`) | `8 / 8` *(unit IDs in S1)* |
| **`qa_06`** | `0.353 / 1.000 / 0.647` | `0.333 / 1.000 / 0.667` | **`0.000 / 0.000`** (`[]`) | `0.000 / 0.000 / 0.000` (`[]`) | `0.000 / 0.000 / 0.000` (`[]`) | `5 / 3` *(unit IDs in S1)* |
| **`qa_10`** | `0.333 / 0.400 / 0.667` | `0.273 / 0.600 / 0.727` | **`0.000 / 0.000`** (`[]`) | `0.000 / 0.000 / 0.000` (`[]`) | `0.000 / 0.000 / 0.000` (`[]`) | `6 / 6` *(unit IDs in S1)* |

*(Exact source integrity and subsection boundary safety held for all valid returned units in `qa_01` and `qa_02`.)*

---

## Per-Question & Special-Check Findings

1. **Root Cause of Stage-1 Gate Failure on `qa_03`, `qa_06`, `qa_10`:**
   Because the Stage-1 prompt displayed segmented `E#.S#` unit labels inside each candidate chunk, `qwen2.5:3b` returned **sentence unit IDs** (e.g., `"E1.S3"`, `"E4.S12"`, `"E2.S1"`) inside `retained_chunks` instead of chunk IDs (`"E1"`, `"E4"`, `"E2"`). Strict ID validation rejected those invalid chunk IDs, leaving `retained_chunks = []` and starving Stage 2 of any retained passages.

2. **`qa_01` (Severe Stage-2 Recall Collapse):**
   Stage 1 correctly retained `["E1"]` (`1706.03762_chunk_5`, `P=1.0, R=1.0`), but Stage 2 collapsed to selecting only `["E1.S2"]` (the Figure 1 overview sentence), missing `E1.S3`–`E1.S12` (**0/5 required facts**, down from **5/5** in single-stage + expansion).

3. **`qa_02` (Only Successful Two-Stage Run):**
   Stage 1 retained `["E1"]` (`chunk_6`, `P=1.0, R=1.0`), and Stage 2 selected `["E1.S12", "E1.S13", "E1.S14", "E1.S15"]` (`P=0.500, R=1.000`), capturing both the gradient-saturation reason (`E1.S13`) and scaling equation (`E1.S14` + `E1.S12` formula). Expansion added 2 irrelevant neighbor units (`E1.S11`, `E1.S16`), giving `3/3` fact coverage at `P=0.333` (vs. single-stage + expansion's `P=0.400`, `R=1.000`).

4. **`qa_06` (Special Check):**
   Stage 1 failed chunk-ID formatting by outputting sentence IDs (`["E4.S3", "E5.S2", "E4.S11", "E4.S12", "E4.S13"]`), causing `retained_chunks = []`. Notably, in its raw output, `qwen2.5:3b` *did* reject `E2` (regularization) and focused on `E4` (plus `E5.S2`), showing the decomposition logic is promising—**if** Stage 1 is given raw chunk text without `E#.S#` sub-IDs.

5. **`qa_10` (Special Check):**
   Stage 1 again output sentence IDs (`["E1.S2", "E2.S1", "E2.S2", "E2.S3", "E2.S4", "E2.S5"]`) instead of `["E1", "E2"]`, causing `retained_chunks = []`. In its raw JSON, it did reject `E3`, `E4`, `E5` (the `why_self_attention` distractors!) and grouped Figures 3 & 5 under `R1`, **but** marked `R1` as `"found"` without flagging Figure 4 as unavailable at `top_k=5`.

---

## Conclusion & Recommendation

**Did the two-stage approach improve precision without materially reducing recall?**  
**No.** In this run, the two-stage pipeline **severely degraded recall** (from `1.000`/`0.667`/`0.600` down to `0.000` on 4 of 5 questions) due to two `qwen2.5:3b` failure modes:
1. **ID-type confusion in Stage 1:** Exposing `E#.S#` labels in Stage 1 caused `qwen2.5:3b` to emit sentence IDs in `retained_chunks` on 3/5 questions (`qa_03`, `qa_06`, `qa_10`).
2. **Over-pruning in Stage 2 (`qa_01`):** Passing only `R1` with a strict minimum-set prompt caused `qwen2.5:3b` to under-select (`E1.S2` only) on `qa_01`.

**Next step if retrying two-stage selection:** Do **not** include `E#.S#` unit IDs in Stage 1 (pass plain chunk text `[E1]..[E5]` only), and evaluate whether `qwen2.5:3b` can reliably emit `["E1", ...]` before passing segmented units in Stage 2.
