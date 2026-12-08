# Task 17 — Requirement-Aware Two-Stage Evidence Selection Report

**Model:** `qwen2.5:3b` (Ollama)  
**Live Calls:** `10` (2 per question across `qa_01`, `qa_02`, `qa_03`, `qa_06`, `qa_10`)  
**Source Integrity:** `exact_source_integrity = True` for all 5 questions  
**Hallucinated IDs:** `0` unknown chunk labels and `0` unknown unit labels across all 5 questions  
**Artifacts:**
- Script: `debug/requirement_aware_selection_experiment.py`
- Results JSON: `debug/requirement_aware_selection_results.json`

---

## 1. Experimental Pipeline (Condition C)

1. **Stage 1 — Atomic Requirement Decomposition & Chunk Routing (`CHUNK_01`..`CHUNK_05`):**
   - Decomposes the question into atomic requirements (`R1..Rk`) without seeing gold annotations.
   - Maps each requirement to supporting chunks (`found` / `uncertain` / `not_found`).
   - Python derives `retained_chunk_labels` deterministically as the union of `supporting_chunks` across `found` and `uncertain` requirements (preserving order, deduplicated), preventing an earlier failure where Qwen listed all 5 chunks in `retained_chunks` despite citing only 2 in `supporting_chunks`.
2. **Stage 2 — Requirement-Aware Sentence Selection (`UNIT_001`..`UNIT_NNN`):**
   - Presents only the Stage-1 retained chunks using fresh `UNIT_NNN` identifiers (no `E#.S#` IDs exposed).
   - Prompts Qwen to select exact supporting units per requirement ID.
3. **Stage 3 — Paragraph-Aware Window-1 Expansion:**
   - Applies `expand_structured_units(..., window_size=1)` within the same paragraph and section, excluding standalone headers and unselected captions.

---

## 2. Macro-Average Comparison (Conditions A vs. B vs. C)

| Condition | Macro Unit Precision | Macro Unit Recall (vs Retrieved) | Macro Irrelevant Ratio | Macro Gold-Chunk Precision | Macro Gold-Chunk Recall | Total Selected Units | Total Relevant Units |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Single-Stage + Exp** | **0.5164** | **0.8533** | **0.4836** | 0.7667 | **0.7667** | 51 | **25** |
| **B: Corrected Two-Stage + Exp (Task 16)** | 0.4682 | 0.7867 | 0.5318 | **0.9000** | **0.7667** | 73 | 23 |
| **C (Raw): Req-Aware Stage 2** | 0.2098 | 0.3133 | 0.7902 | 0.4667 | 0.6667 | 59 | 10 |
| **C (Expanded): Req-Aware Stage 3 + Exp** | 0.1934 | 0.4400 | 0.8066 | 0.4667 | 0.6667 | 80 | 14 |

- **Stage 1 Routing Macro-Average:** Gold-Chunk Precision = `0.4167`, Gold-Chunk Recall = `0.8667`.
- **Stage 2 Conditional Macro-Average (within Stage-1 retained chunks):** Precision = `0.2098`, Recall = `0.3400`.

---

## 3. Per-Question Results (A vs. B vs. C)

### 3.1 `qa_01` — Overall Transformer Architecture
- **Gold chunks:** `['1706.03762_chunk_5']` (10 gold units: `E1.S3..E1.S12`, all retrieved).
- **Stage 1:** Decomposed 5 requirements (`R1..R5`), retained `['CHUNK_01', 'CHUNK_04', 'CHUNK_02']` (`chunk_5`, `chunk_8`, `chunk_7`) → Chunk `P=0.3333`, `R=1.0000`.
- **Stage 2 (Raw):** Selected `21` units (`2` relevant: `E1.S3, E1.S4`; `19` irrelevant across `E1`, `E2`, `E4`) → Cond `P=0.0952`, `R=0.2000`.
- **Stage 3 (+Exp):** Added `10` units (`+1` relevant `E1.S5`; `+9` irrelevant) → `31` total units (`3` relevant).

| Metric | A (Single-Stage + Exp) | B (Task 16 + Exp) | C (Raw) | C (+Exp) |
| :--- | :---: | :---: | :---: | :---: |
| Total / Relevant Units | 11 / 10 | 38 / 10 | 21 / 2 | 31 / 3 |
| Unit Precision | **0.9091** | 0.2632 | 0.0952 | 0.0968 |
| Unit Recall (Retrieved) | **1.0000** | **1.0000** | 0.2000 | 0.3000 |
| Irrelevant Unit Ratio | **0.0909** | 0.7368 | 0.9048 | 0.9032 |
| Gold-Chunk P / R | **1.0000 / 1.0000** | 0.5000 / 1.0000 | 0.3333 / 1.0000 | 0.3333 / 1.0000 |

### 3.2 `qa_02` — Why Scale Dot Products by $1/\sqrt{d_k}$
- **Gold chunks:** `['1706.03762_chunk_6']` (2 gold units: `E1.S13, E1.S14`, all retrieved).
- **Stage 1:** Decomposed 5 requirements (`R1, R2` on-topic; `R3, R4, R5` off-topic about Multi-Head Attention, positional embeddings, and dot vs. additive attention). Retained `['CHUNK_01', 'CHUNK_02', 'CHUNK_04', 'CHUNK_05']` (`chunk_6`, `chunk_15`, `chunk_18`, `chunk_3`) → Chunk `P=0.2500`, `R=1.0000`.
- **Stage 2 (Raw):** Model emitted `"requirement_id": "title"` instead of `R1..R5` and selected only `['UNIT_045', 'UNIT_046']` (`E4.S7, E4.S8` from `chunk_18`), missing `chunk_6` completely → `reqs_with_retrieved_but_no_selected = ['R1', 'R2', 'R3', 'R4', 'R5']`, Cond `P=0.0000`, `R=0.0000`.
- **Stage 3 (+Exp):** Added `E4.S6` (`+0` relevant, `+1` irrelevant) → `3` total units (`0` relevant).

| Metric | A (Single-Stage + Exp) | B (Task 16 + Exp) | C (Raw) | C (+Exp) |
| :--- | :---: | :---: | :---: | :---: |
| Total / Relevant Units | 5 / 2 | 14 / 2 | 2 / 0 | 3 / 0 |
| Unit Precision | **0.4000** | 0.1429 | 0.0000 | 0.0000 |
| Unit Recall (Retrieved) | **1.0000** | **1.0000** | 0.0000 | 0.0000 |
| Irrelevant Unit Ratio | **0.6000** | 0.8571 | 1.0000 | 1.0000 |
| Gold-Chunk P / R | **1.0000 / 1.0000** | **1.0000 / 1.0000** | 0.0000 / 0.0000 | 0.0000 / 0.0000 |

### 3.3 `qa_03` — Multi-Head Attention Definition, Heads/Dimensions, Benefits
- **Gold chunks:** `['1706.03762_chunk_6', '1706.03762_chunk_7']` (6 gold units retrieved: `E4.S15, E4.S16, E1.S3, E1.S4, E1.S6, E1.S7`).
- **Stage 1:** Cleanly decomposed 3 requirements (`R1..R3`), retained `['CHUNK_04', 'CHUNK_01', 'CHUNK_05']` (`chunk_6`, `chunk_7`, `chunk_11`) → Chunk `P=0.6667`, `R=1.0000`.
- **Stage 2 (Raw):** Over-selected `26` units (`E4.S3..E4.S14` and `E1.S3..E1.S16`): captured `4` relevant units (`E1.S3, E1.S4, E1.S6, E1.S7`), missed `E4.S15, E4.S16`, and added `22` irrelevant units → Cond `P=0.1538`, `R=0.6667`.
- **Stage 3 (+Exp):** Added `E1.S2` (`+0` relevant, `+1` irrelevant) → `27` total units (`4` relevant).

| Metric | A (Single-Stage + Exp) | B (Task 16 + Exp) | C (Raw) | C (+Exp) |
| :--- | :---: | :---: | :---: | :---: |
| Total / Relevant Units | 6 / 4 | 11 / 4 | 26 / 4 | 27 / 4 |
| Unit Precision | **0.6667** | 0.3636 | 0.1538 | 0.1481 |
| Unit Recall (Retrieved) | **0.6667** | **0.6667** | **0.6667** | **0.6667** |
| Irrelevant Unit Ratio | **0.3333** | 0.6364 | 0.8462 | 0.8519 |
| Gold-Chunk P / R | **1.0000** / 0.5000 | **1.0000** / 0.5000 | **1.0000 / 1.0000** | **1.0000 / 1.0000** |

### 3.4 `qa_06` — Training Datasets, Optimizer, and Learning Rate Schedule
- **Gold chunks:** `['1706.03762_chunk_12']` (6 gold units retrieved: `E4.S2, E4.S3, E4.S4, E4.S12, E4.S13, E4.S14`).
- **Stage 1:** Decomposed 5 requirements (`R1..R5`, including off-topic `R5` hardware configuration). Retained `['CHUNK_04', 'CHUNK_05']` (`chunk_12`, `chunk_14`) → Chunk `P=0.5000`, `R=1.0000`.
- **Stage 2 (Raw):** Selected `5` units (`3` relevant: `E4.S2, E4.S3, E4.S12`; `2` irrelevant: `E5.S4, E5.S6`). Marked `R2` (LR schedule) and `R5` (hardware) as `not_found` (`reqs_with_retrieved_but_no_selected = ['R2', 'R5']`) → Cond `P=0.6000`, `R=0.5000`.
- **Stage 3 (+Exp):** Added `5` units (`+2` relevant `E4.S4, E4.S13`; `+3` irrelevant `E5.S3, E5.S5, E5.S7`) → `10` total units (`5` relevant), raising recall from `0.5000` to `0.8333`.

| Metric | A (Single-Stage + Exp) | B (Task 16 + Exp) | C (Raw) | C (+Exp) |
| :--- | :---: | :---: | :---: | :---: |
| Total / Relevant Units | 18 / 6 | 7 / 4 | 5 / 3 | 10 / 5 |
| Unit Precision | 0.3333 | **0.5714** | 0.6000 (raw) | 0.5000 |
| Unit Recall (Retrieved) | **1.0000** | 0.6667 | 0.5000 | 0.8333 |
| Irrelevant Unit Ratio | 0.6667 | **0.4286** | 0.4000 (raw) | 0.5000 |
| Gold-Chunk P / R | 0.5000 / 1.0000 | **1.0000 / 1.0000** | 0.5000 / 1.0000 | 0.5000 / 1.0000 |

### 3.5 `qa_10` — Attention Visualizations in Figures 3, 4, and 5
- **Gold chunks:** `['1706.03762_chunk_23', '1706.03762_chunk_24', '1706.03762_chunk_25']` (`chunk_24` unretrieved; `5` gold units retrieved: `E2.S1, E2.S2` in `chunk_23`, `E1.S1, E1.S2, E1.S3` in `chunk_25`).
- **Stage 1:** Decomposed 5 requirements (`R1..R5`), but failed to split Figures 3, 4, and 5 into separate requirements and invented off-topic `R2` (complexity) and `R4` (benefits/limitations). Retained `['CHUNK_01', 'CHUNK_04', 'CHUNK_05']` (`chunk_25`, `chunk_10`, `chunk_11`), dropping gold `CHUNK_02` (`chunk_23`) → Chunk `P=0.3333`, `R=0.3333`.
- **Stage 2 (Raw):** Selected `5` units (`1` relevant `E1.S3`, `4` irrelevant `E5.S5, E5.S10, E5.S11, E5.S12`), marking `R2, R4` as `not_found` (`reqs_with_retrieved_but_no_selected = ['R2', 'R4']`) → Cond `P=0.2000`, `R=0.3333`, End-to-End `R=0.2000`.
- **Stage 3 (+Exp):** Added `4` units (`+1` relevant `E1.S2`; `+3` irrelevant `E5.S4, E5.S6, E5.S9`) → `9` total units (`2` relevant).

| Metric | A (Single-Stage + Exp) | B (Task 16 + Exp) | C (Raw) | C (+Exp) |
| :--- | :---: | :---: | :---: | :---: |
| Total / Relevant Units | 11 / 3 | 3 / 3 | 5 / 1 | 9 / 2 |
| Unit Precision | 0.2727 | **1.0000** | 0.2000 | 0.2222 |
| Unit Recall (Retrieved) | **0.6000** | **0.6000** | 0.2000 | 0.4000 |
| Irrelevant Unit Ratio | 0.7273 | **0.0000** | 0.8000 | 0.7778 |
| Gold-Chunk P / R | 0.3333 / 0.3333 | **1.0000 / 0.3333** | 0.5000 / 0.3333 | 0.5000 / 0.3333 |

---

## 4. Phase 5 Diagnostic Findings & Root Causes

1. **Requirement Hallucination in Stage 1 (`qwen2.5:3b`):**
   - Without gold guidance, `qwen2.5:3b` frequently padded its decomposition to 5 requirements with off-topic sub-questions (`qa_02` `R3..R5`, `qa_06` `R5`, `qa_10` `R2, R4`).
   - Because retained chunks are the union of supporting chunks across requirements, off-topic requirements dragged irrelevant chunks into Stage 2 (Stage-1 chunk precision dropped from Task 16's `0.9000` to `0.4167`).
2. **Failure to Decompose Multi-Target Figure References (`qa_10`):**
   - `qa_10` explicitly asks about Figures 3, 4, and 5, yet Stage 1 collapsed them into generic requirements (`R1, R3, R5`) and missed `CHUNK_02` (`chunk_23`), lowering gold-chunk recall in Stage 1 to `0.3333`.
3. **Stage-2 Requirement-ID Schema Drift (`qa_02`):**
   - On `qa_02`, Stage 2 returned `"requirement_id": "title"` instead of `R1..R5` and selected two units from `chunk_18` (`E4.S7, E4.S8`), resulting in `0.0000` precision and `0.0000` recall despite `chunk_6` being retained.
4. **Stage-2 Span Over-Selection (`qa_01`, `qa_03`):**
   - On `qa_01` and `qa_03`, mapping multiple requirements to overlapping chunks led Stage 2 to select contiguous blocks of 21 and 26 units respectively, severely degrading precision (`0.0952` on `qa_01`, `0.1538` on `qa_03`) without improving unit recall over Condition A or B.
5. **Where Expansion Helped vs. Hurt:**
   - Paragraph-aware window-1 expansion recovered missed relevant units on `qa_01` (`+E1.S5`), `qa_06` (`+E4.S4, +E4.S13`, boosting recall from `0.5000` to `0.8333`), and `qa_10` (`+E1.S2`), raising macro unit recall from `0.3133` to `0.4400`, at the cost of adding `18` irrelevant neighbor units across the 5 questions (`+9` on `qa_01` alone).

**Conclusion:** With `qwen2.5:3b`, free-form Stage-1 requirement decomposition + requirement-conditioned Stage-2 selection (Condition C) underperformed both Condition A (single-stage + expansion) and Condition B (Task 16 corrected two-stage + expansion) on macro unit precision (`0.1934` vs `0.5164` / `0.4682`), macro unit recall (`0.4400` vs `0.8533` / `0.7867`), and gold-chunk precision (`0.4667` vs `0.7667` / `0.9000`).
