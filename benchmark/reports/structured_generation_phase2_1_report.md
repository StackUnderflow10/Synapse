# Structured Generation Phase 2.1 Report: Application-Derived Sufficiency

**Development paper:** `1706.03762` (*Attention Is All You Need*, `data/papers/1706.03762.pdf`)  
**Output directory:** `benchmark/outputs/dev_structured_gen_phase2_1_1706_03762_20261230_154749/`  
**Model & fixed decoding:** `qwen2.5:3b`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`  
**Retrieval:** Fixed V2 Hybrid RRF@8 (`10` answerable, `4` unanswerable development questions).

---

## 1. Diagnostic Audit of Existing Phase 2 Outputs (No Model Rerun)

Re-processing all 14 Stage A responses from `dev_structured_gen_phase2_1706_03762_20261230_140638` regardless of `model_sufficient` revealed:
- **Exact quote validation was NOT 0%:** On the 10 answerable questions, `1706_q01` (`2/2`), `q04` (`2/2`), `q05` (`2/2`), `q06` (`1/1`), `q07` (`1/1`), `q08` (`1/1`), and `q09` (`2/2`) achieved `100%` exact substring quotation validation; `q02`, `q03`, and `q10` achieved `1/2`. All 14/14 had valid `evidence_id`s and zero duplicate required facts.
- **Why the model disagreed with validated facts:** On `q04`–`q08`, `qwen2.5:3b` emitted `"sufficient": false` as the first JSON field and then echoed those same facts into `missing_facts` even after finding exact supporting quotes for them. On `q01`, `q09`, `q10`, application logic would have passed (`app_pass=True`, `agrees=False`).
- **False-positive risk on `1706_q13` (Llama-3):** `qwen2.5:3b` extracted generic `"Parameter count"` and `"Context window"` quotes from `1706.03762` (`2/2` exact substring quotes, `miss=0`), proving that exact substring matching does **not** establish semantic relevance to `"Llama-3"`.

---

## 2. Phase 2.1 Implementation (`debug/structured_generation/`)

- **Schema (`schema.py`):** Replaced `sufficient` boolean with `RequiredFact(fact_id, description)`, `SupportedFactV2_1(fact_id, evidence_id, quote)`, and `EvidenceSufficiencyAssessmentV2_1(required_facts, supported_facts, missing_fact_ids, reason)`.
- **Prompt (`prompts.py`):** Added `SUFFICIENCY_ASSESSMENT_PROMPT_v2_1` (no `sufficient` boolean, no echoable placeholder example).
- **Application-derived validator (`validator.py`):** `validate_sufficiency_assessment_v2_1()` verifies unique `fact_id`s, non-duplicate descriptions, valid `fact_id` and `evidence_id` references, exact NUL-sanitized substring quotations, valid `missing_fact_ids`, empty `missing_fact_ids`, and per-`fact_id` coverage (`uncovered_fact_ids == []`). Semantic entailment remains `"unverified_exact_quote_only"`.
- **Unit tests (`tests/test_structured_generation_phase2_1.py`):** All **13/13** tests across Phase 1, Phase 2, and Phase 2.1 passed.

---

## 3. Phase 1 vs. Phase 2.1 Development Results (14 Questions)

| Metric | Arm A: Phase 1 Single-Stage | Arm B: Phase 2.1 App-Derived Sufficiency | Target |
|---|---:|---:|---|
| **Answerable (N = 10)** | | | |
| Stage A JSON / Schema Valid | N/A | **10 / 10** | — |
| Stage A Passed | N/A | **1 / 10** (`1706_q01`) | `>= 8/10` (Missed) |
| Answered w/ Valid Citations | 10 / 10 | 1 / 10 | — |
| Placeholder Echoes | 1 / 10 (`1706_q01`) | **0 / 10** | `0` (Met) |
| Unknown Evidence IDs Passed | 0 | **0** | `0` (Met) |
| Mean Latency (s) | 2.99s | 3.35s (`46.96s` total) | — |
| **Unanswerable (N = 4)** | | | |
| Stage A JSON / Schema Valid | N/A | **4 / 4** | — |
| Correctly Abstained | 0 / 4 | **4 / 4** | `4/4` (Met) |
| Hallucinations w/ Valid Cites | 4 / 4 | **0 / 4** | `0/4` (Met) |

---

## 4. Manual Inspection & Root Cause of `1/10` Answerable Pass Rate

- **`1706_q01` (Passed Stage A & Stage B):** Stage A defined `F1` (encoder layers) and `F2` (decoder layers) with `100%` exact substring quotes (`1.0`) and `missing_fact_ids=[]`. Stage B produced: *"The Transformer encoder and decoder stacks each contain 6 identical layers [E1]."*
- **`1706_q02`–`1706_q10` (9/10 answerable failed Stage A) & `1706_q11`–`1706_q14` (4/4 unanswerable):** Every single one of these `13/14` assessments failed with **`unknown_missing_fact_id: F2`** (when `n_required_facts=1`) or **`unknown_missing_fact_id: F3`** (when `n_required_facts=2`). `qwen2.5:3b` listed `F1` (or `F1, F2`) in `required_facts` and `supported_facts`, and then hallucinated the next sequential ID (`F2` or `F3`) inside `missing_fact_ids` even when no such required fact existed.
- **Implication:** The application-side validator worked exactly as designed—rejecting invalid `missing_fact_ids` instead of silently ignoring them—and exposed that `qwen2.5:3b` struggles with cross-field ID consistency when asked to populate `missing_fact_ids` alongside `required_facts`.
- **Target status:** Unanswerable abstention (`4/4`) and zero unknown IDs (`0`) were met, while the answerable Stage A development target (`>= 8/10`) was **not met (`1/10`)**.
