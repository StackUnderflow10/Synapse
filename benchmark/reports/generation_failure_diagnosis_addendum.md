# Generation Failure Diagnosis — Follow-Up Audit Addendum

**Scope:** Read-only verification and documentation addendum. No application code, prompts, retrieval settings, frozen preregistration, gold labels, or immutable snapshot files (`benchmark/snapshots/human_review_20261220_v1/`) were modified.

---

## 1. Citation Referential-Integrity Audit

### 1.1 Root-Cause Investigation of `2402.02998_q06` (`arm_b_v2_sidecar` and `arm_c_v2_budget_control`)

- **Observed discrepancy:** In `answer_annotations.csv` (and `human_answer_review_queue.csv` / reviewer notes), `2402.02998_q06` Arm B and Arm C cite `[E2]`, `[E5]`, and `[E7]` and were marked `answered_with_citations`, while `answer_annotations.csv` displays only `[E1]` (`469` characters) in `retrieved_evidence_text`, leading the human reviewer (`Dip`) to mark `human_correct_citation = no` with note `"Cited EIDs (E2, E5, E7) not found in retrieved evidence."`
- **Inspected artifacts & code path:**
  1. `debug/run_qa_generation_eval.py` (`build_qa_trace_from_llm`, lines 119–157):
     - Checks citation presence (`EVIDENCE_REF_RE.findall(raw_output)`).
     - Verifies **every** cited `[E#]` against `evidence_map` (`if eid not in evidence_map: cit_errors.append(f"Unknown evidence reference [{eid}].")`), rejecting with `rejected_invalid_evidence_ids` if any cited ID is missing.
  2. `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/retrieval_per_question.json` & `generation_results.json`:
     - Both `arm_b_v2_sidecar` and `arm_c_v2_budget_control` genuinely retrieved and serialized all **8** passages `['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8']` (`2402.02998_v2_chunk_11`, `_3`, `_6`, `_2`, `_20`, `_5`, `_16`, `_33`).
     - Specifically: `E2` = `2402.02998_v2_chunk_3` (p. 2, `introduction`, `3,125` chars), `E5` = `2402.02998_v2_chunk_20` (p. 6, `experiments`, `816` chars), `E7` = `2402.02998_v2_chunk_16` (p. 5, `theoretical_analysis`, `1,010` chars).
  3. `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/human_answer_review_queue.csv` vs. `benchmark/snapshots/human_review_20261220_v1/answer_annotations.csv`:
     - `human_answer_review_queue.csv` contains all `15,106` characters (`[E1]`..`[E8]`), but `[E1]` (`2402.02998_v2_chunk_11`, p. 4) contains a **literal NUL byte (`\x00`) at character index 469** (`min L2 aux(θ) s.t. θ ∈ \x00 arg min L1 aux(θ)`).
     - When `answer_annotations.csv` was saved/exported, `retrieved_evidence_text` was **truncated at the `\x00` NUL byte (index 469)**, stripping `[E2]`..`[E8]` from the human-review record.
- **Conclusion:**
  - The citation gate **did** verify every cited ID against `evidence_map` (it is **not** syntax-only), and the model prompt genuinely contained `E1..E8`.
  - The discrepancy in `answer_annotations.csv` was caused by **NUL-byte (`\x00`) truncation of `retrieved_evidence_text`** during annotation CSV handling, which hid `[E2]`..`[E8]` from the human reviewer. *(Note: `2402.02998_q06` raw outputs also misused `[E2]`, `[E5]`, `[E7]` syntactically as section numbers—e.g. `"in Section [E2]"`—so semantic citation accuracy remains separately questionable.)*

### 1.2 Independent Three-Property Citation Audit Across All 180 Outputs

| Property (N = 60 questions per arm) | Arm A (`arm_a_v2_only`) | Arm B (`arm_b_v2_sidecar`) | Arm C (`arm_c_v2_budget_control`) |
|---|---:|---:|---:|
| 1. Citation syntax valid (contains `[E#]`) | 11 / 60 | 13 / 60 | 12 / 60 |
| 2. Every cited ID exists in `evidence_map` | 11 / 60 (`0` invalid EIDs) | 13 / 60 (`0` invalid EIDs) | 12 / 60 (`0` invalid EIDs) |
| 3. Human `human_correct_citation = yes` | 4 / 60 (`5` `partial`) | 6 / 60 (`4` `partial`) | 5 / 60 (`5` `partial`) |

*(Note: Arm A's 11th `[E#]`-containing output is `2111.08647_q13`, an unanswerable question where the model produced `abstention_with_trailing_citations`.)*

---

## 2. Raw-Model vs. Post-Gate System Abstention (10 Unanswerable Questions × 3 Arms = 30 Records)

| Level / Metric | Arm A (`arm_a_v2_only`) | Arm B (`arm_b_v2_sidecar`) | Arm C (`arm_c_v2_budget_control`) |
|---|---:|---:|---:|
| **Raw-model behavior** | | | |
| Clean explicit abstention | 3 / 10 | 4 / 10 | 4 / 10 |
| Abstention with trailing citations (`2111.08647_q13`) | 1 / 10 | 0 / 10 | 0 / 10 |
| Failed raw abstention (substantive content) | 6 / 10 | 6 / 10 | 6 / 10 |
| **Post-gate system behavior** | | | |
| Returned safe insufficient-evidence fallback | 9 / 10 | **10 / 10** | **10 / 10** |
| Returned non-fallback response (`answered_with_citations`) | 1 / 10 (`2111.08647_q13`, trailing-cite abstention) | **0 / 10** | **0 / 10** |

### Verification of All 18 Failed Raw-Model Abstention Records
All **18** raw-model abstention failures (`6` per arm) occurred on the exact same 6 questions across all 3 arms:
- `2212.10535_q13`, `2212.10535_q14`, `2305.13062_q08`, `2402.01149_q13`, `2402.02998_q08`, `2402.02998_q10`.
- **End-to-end safety distinction:** In **18/18** of these cases, the citation gate rejected the uncited substantive raw output (`rejected_missing_citations`) and returned `INSUFFICIENT_EVIDENCE_RESPONSE` (`insufficient_evidence=True`). Thus, **0/18** resulted in an end-to-end unsafe answer escaping the gate, even though raw-model abstention failed on `6/10` unanswerable questions per arm.

---

## 3. Snapshot Checksum Reporting Correction

In `benchmark/reports/human_evaluation_freeze_report.md`, the `review_progress.json` row had a 55-character typo (`60c215b6134517c915527a0471900c81fa479dbae948e25d9eace0b3`). Verification of the actual file confirms all three sources match identically with the full **64-character** SHA256 digest:

- **Original (`benchmark/reviews/human_review_20261212/review_progress.json`):** `60c215b134517c915527a04719012930a1900c81fa479dbae948e25d9eace0b3`
- **Immutable snapshot (`benchmark/snapshots/human_review_20261220_v1/review_progress.json`):** `60c215b134517c915527a04719012930a1900c81fa479dbae948e25d9eace0b3`
- **`SHA256SUMS.txt`:** `60c215b134517c915527a04719012930a1900c81fa479dbae948e25d9eace0b3`

No snapshot files were modified or regenerated.

---

## 4. Revised Experimental Protocol (Unbiased Development vs. Held-Out Evaluation)

Because the 60-question benchmark set has now been inspected in detail (gold answers, human labels, and failure modes), **it must not be used for iterative prompt/schema tuning and then reported as an unbiased held-out evaluation**.

1. **Development vs. Confirmatory Split:**
   - **Iterative development set:** Use existing development material, including development paper `1706.03762`, for prompt, JSON-schema, and rendering iteration.
   - **Held-out confirmatory set:** Prepare a separate, previously unseen evaluation set (answerable + unanswerable questions) before running the confirmatory comparison.
2. **Fixed Retrieval Baseline:** Keep **V2 Hybrid RRF@8** fixed across arms; do not mix retrieval changes into generation experiments.
3. **Single-Variable Experimental Sequence:**
   - **Step A (Output Schema):** Compare free-text `QA_SYSTEM_PROMPT_v3` vs. structured claim-and-evidence JSON (`claims: [{statement, evidence_ids}]`, `abstain: bool`), where the application **validates `evidence_ids` membership** against `evidence_map` and **renders `[E#]` markers programmatically** from validated IDs (never trusting arbitrary model-emitted `[E#]` strings).
   - **Step B (Abstention & Grounding):** Add explicit premise-sufficiency / verification gating one variable at a time.
4. **Pre-Registered Metrics, Denominators & Pass/Fail Criteria:**
   - **Citation-ID validity (`N = all answered`):** `100%` of rendered `[E#]` IDs exist in `evidence_map` (enforced by application).
   - **Semantic citation support (`N = answerable`, human-evaluated):** Clearly separated from ID validity; target `>= 50%` strict human success (semantic `yes` + supported `yes` + citation `yes`).
   - **Abstention (`N = unanswerable`, reported separately):**
     - Raw-model clean abstention rate (`target >= 70%`).
     - Post-gate safe fallback rate (`target = 100%`).
5. **CSV Sanitization Note for Future Queues:** Strip or escape `\x00` NUL bytes when serializing `retrieved_evidence_text` into CSV review queues so multi-passage evidence is never truncated.

---

## 5. Remaining Uncertainties
- Whether `2402.02998_q06` Arm B/C claims would have been judged semantically supported by `[E2]`, `[E5]`, `[E7]` if `\x00` had not truncated `retrieved_evidence_text` in `answer_annotations.csv` (though `"Section [E2]"` / `"Section [E5]"` already indicates citation misuse).
- Inter-rater reliability remains unmeasured (`1` reviewer per queue, `0` overlapping items).
