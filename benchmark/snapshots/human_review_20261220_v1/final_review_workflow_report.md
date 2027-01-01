# Human Evidence Review Dashboard & Evaluation Hardening Report

**Review workspace:** `benchmark/reviews/human_review_20261212/`  
**Source experiment:** `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/`  
**Status:** Ready for human review. No human labels have been auto-filled or inferred, no passage has been marked `visually_verified`, and no architecture-promotion decision is made here.

---

## 1. Local Dashboard Implementation & Launch Instructions

- **Implementation:** [human_review_dashboard.py](file:///W:/Synapse/debug/human_review_dashboard.py) using Python standard library `ThreadingHTTPServer` (no new external dependencies).
- **Launch command:**
  ```powershell
  .\.venv\Scripts\python.exe debug/human_review_dashboard.py --host 127.0.0.1 --port 8765
  ```
- **URL:** `http://127.0.0.1:8765/`
- **Features:**
  - **Mapping Review (29 records):** Displays question, gold quote, full-page PDF PNG, bounding-box crop PNG, V2 prose preview, V3.1 structured preview, extraction method, ambiguity/review flags, and enforces the 7 allowed `human_decision_category` values and `reviewed`/`needs_followup` statuses.
  - **Answer Review (180 records = 60 questions × 3 arms):** Groups all 3 arms per question under deterministic anonymous labels (`X`, `Y`, `Z`, `seed=42` in `anonymous_arm_mapping.json`), hides actual arm names until all 180 records are `reviewed`, separates `raw_model_output` from `post_gate_answer`, keeps `expected_answer` behind a collapsible toggle, and enforces `yes`/`no`/`partial`/`na` labels.
  - **Incremental Save, Resume & Export:** Saves every completed record immediately to disk, resumes cleanly on restart, validates required fields, and refuses to export incomplete records.

---

## 2. Where Review Annotations Are Saved

- `benchmark/reviews/human_review_20261212/mapping_annotations.csv`
- `benchmark/reviews/human_review_20261212/answer_annotations.csv`
- `benchmark/reviews/human_review_20261212/anonymous_arm_mapping.json`
- `benchmark/reviews/human_review_20261212/review_progress.json`
- `benchmark/reviews/human_review_20261212/annotation_validation_report.json`
- `benchmark/reviews/human_review_20261212/reviewer_guide.md`
- `benchmark/reviews/human_review_20261212/context_budget_audit.json`
- Original queue CSVs in `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/` remain untouched.

---

## 3. Mapping Review Progress & Unresolved Cases

- **Total:** `29` | **Reviewed:** `0` | **Needs Follow-up:** `0` | **Pending:** `29`
- **Priority unresolved cases:** `2305.13062_q06` (*Antoine Salamin*), both ambiguous prose spans in `2402.01149_q04`, and all `22` spans flagged `requires_visual_review`.

---

## 4. Answer Review Progress (By Question & Arm)

- **Total:** `180` (`60` questions × `3` blinded arms) | **Reviewed:** `0` | **Needs Follow-up:** `0` | **Pending:** `180`
- **By arm:** `arm_a_v2_only` (`0/60` reviewed), `arm_b_v2_sidecar` (`0/60` reviewed), `arm_c_v2_budget_control` (`0/60` reviewed).

---

## 5. Annotation Validation Results

- `annotation_validation_report.json`: `valid: true`, `mapping_errors: []`, `answer_errors: []`.

---

## 6. Hardened Numerical & Table Verifier (`debug/numerical_relationship_verifier_v2.py`)

- Isolated V2 verifier enforces:
  - Explicit row **and** column identification before returning `relationship_validated` (unspecified row/column returns `number_found_relationship_unverified`).
  - Table structure integrity checks (`ambiguous_table_structure` for duplicate/empty/merged headers or misaligned row lengths).
  - Visual-review gating (`requires_visual_review` for flagged tables and equations).
  - Separation of literal/normalized/symbol equation checks from `semantic_mathematical_correctness: "pending_human_review"`.
- Verified against the `2111.08647` Table 1 CIC case (`118` -> `Classes`, `14,790` -> `Unlabeled`), plus 109 total passing tests across [test_human_review_and_hardening.py](file:///W:/Synapse/tests/test_human_review_and_hardening.py) and the existing regression suites.

---

## 7. Tokenizer Availability & Context-Budget Limitations (`debug/context_budget_audit.py`)

- **Tokenizer availability:** `exact_tokenizer_available: false` (`Qwen/Qwen2.5-3B-Instruct` HF tokenizer unavailable offline, `tiktoken` not installed, Ollama `/api/tokenize` returned HTTP 404).
- **Counting method:** Explicitly labeled `lexical_subword_proxy_v1` (NOT a model tokenizer).
- **Tolerance audit (±5%, `context_budget_audit.json`):**
  - `within_tolerance_count`: `41 / 60`
  - `outside_tolerance_count`: `19 / 60` (due to ~500-word V2 chunk granularity where adding another whole chunk would exceed Arm B's target budget)
  - Mean lexical proxy counts: Arm A `3254.7`, Arm B target `3552.0`, Arm C actual `3395.4`.

---

## 8. Remaining Work Before Any Promotion Decision

1. Complete human review of all `29` mapping records in `mapping_annotations.csv`.
2. Complete blinded human review of all `180` answer records in `answer_annotations.csv`.
3. Export completed annotations and compute human-verified accuracy, citation support, and numerical/table correctness before making any architecture-promotion decision.
