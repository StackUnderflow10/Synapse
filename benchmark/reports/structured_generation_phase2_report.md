# Structured Generation Phase 2 Report: Evidence Sufficiency & Abstention

**Development paper:** `1706.03762` (*Attention Is All You Need*, `data/papers/1706.03762.pdf`)  
**Output directory:** `benchmark/outputs/dev_structured_gen_phase2_1706_03762_20261230_140638/`  
**Model & fixed decoding:** `qwen2.5:3b`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`  
**Retrieval:** Fixed V2 Hybrid RRF@8 (`10` answerable, `4` unanswerable development questions).

---

## 1. Implementation Summary (`debug/structured_generation/`)

1. **Prompt placeholder removal (`STRUCTURED_QA_SYSTEM_PROMPT_v2`):** Removed the example `"Concise atomic factual claim supported by the cited passage."` and separated instructions from schema fields.
2. **Two-stage flow (`run_dev_1706_phase2.py`, `validator.py`):**
   - **Stage A (`SUFFICIENCY_ASSESSMENT_PROMPT_v1`):** Outputs `EvidenceSufficiencyAssessment` (`sufficient`, `required_facts`, `supported_facts`, `missing_facts`, `reason`). Application-side `validate_sufficiency_assessment()` enforces valid JSON, `sufficient=True`, non-empty `required_facts`, empty `missing_facts`, valid `evidence_id` membership, exact substring quotation match (after `\x00` sanitization), and `len(supported_facts) >= len(required_facts)`.
   - **Stage B (`STRUCTURED_QA_SYSTEM_PROMPT_v2`):** Invoked ONLY if Stage A passes, restricted strictly to Stage A's `approved_evidence_ids`. If Stage A rejects, Stage B is skipped and `INSUFFICIENT_EVIDENCE_RESPONSE` is returned.

---

## 2. Phase 1 (Arm A) vs. Phase 2 (Arm B) Development Results

| Metric | Arm A: Phase 1 Single-Stage | Arm B: Phase 2 Two-Stage |
|---|---:|---:|
| **Answerable (N = 10)** | | |
| Stage A JSON / Schema Valid | N/A | **10 / 10** |
| Stage A Passed | N/A | **0 / 10** |
| Answerable Questions Answered (w/ Valid Cites) | **10 / 10** | **0 / 10** |
| Answerable False Abstentions | **0 / 10** | **10 / 10** |
| Placeholder Echoes (`1706_q01`) | 1 / 10 | 0 / 10 |
| Claims Without Evidence | 0 | 0 |
| **Unanswerable (N = 4)** | | |
| Stage A JSON / Schema Valid | N/A | **4 / 4** |
| Unanswerable Correctly Abstained | **0 / 4** | **4 / 4** |
| Hallucinated Answers w/ Valid Citations | **4 / 4** | **0 / 4** |
| **Latency (All 14 Questions)** | | |
| Mean Latency (s) | 6.31s | 3.11s *(Stage B skipped)* |
| Total Latency (s) | 88.32s | 43.55s *(Stage B skipped)* |

---

## 3. Manual Inspection of All 14 Results & Spotlight Cases

- **`1706_q01` (Placeholder echo):** Arm A echoed `"Concise atomic factual claim supported by the cited passage [E1] [E2]."` Arm B produced no placeholder echo (`0/14`), but Stage A emitted `"sufficient": false` despite finding a `supported_fact` in `E1`, causing fallback abstention.
- **`1706_q11` (ImageNet — unanswerable):** Arm A hallucinated `"ImageNet Top-1 accuracy did not improve with the Transformer architecture [E6]."` Arm B Stage A set `sufficient=false`, `supported_facts=[]`, `missing_facts=["ImageNet Top-1 accuracy of Transformer"]`, and abstained cleanly.
- **`1706_q13` (Llama-3 — unanswerable):** Arm A hallucinated `"Llama-3 reported a parameter count and context window of 64 for dk and dv respectively [E1] [E7]."` Arm B Stage A set `sufficient=false` and abstained cleanly.
- **`1706_q14` (Carbon footprint — unanswerable):** Arm A hallucinated `"The carbon footprint in kg CO2eq reported for training the Transformer was 3.5 days [E4]."` Arm B Stage A set `sufficient=false`, `supported_facts=[]`, and abstained cleanly.
- **Root cause of `0/10` Stage A pass rate on answerable questions (`1706_q01`–`1706_q10`):**
  In `EvidenceSufficiencyAssessment`, `"sufficient"` is generated as the **very first JSON field** before `required_facts`, `supported_facts`, and `missing_facts`. Under `qwen2.5:3b`, the model defaulted to `"sufficient": false` upfront on all 14/14 questions—even on `1706_q01`, `1706_q02`, and `1706_q06` where it subsequently populated `supported_facts` with passage quotes!

---

## 4. Direct Decision

1. **Does the new approach prevent the previous abstention failures?**  
   **Yes**—unanswerable abstention improved from `0/4` (Phase 1) to `4/4` (Phase 2), eliminating all 4 fabricated answers (`1706_q11`–`1706_q14`).
2. **Does it introduce unnecessary abstention on answerable questions?**  
   **Yes, severely (`10/10` answerable questions abstained)** because `qwen2.5:3b` generated `"sufficient": false` as the first JSON field before extracting `supported_facts`.
3. **Does the evidence-sufficiency stage actually improve claim support?**  
   **Not yet measurable on answerable questions** because Stage B was skipped on all `10/10` answerable items. On unanswerable items, it eliminated unsupported/fabricated claims (`0/4` vs `4/4`).
4. **Is the added latency acceptable?**  
   Latency was `3.11s` mean (`43.55s` total) only because Stage B was skipped; true two-stage latency on answered questions was not observed.

**Next step (do not auto-start Phase 3):** Reorder `EvidenceSufficiencyAssessment` so `required_facts`, `supported_facts`, and `missing_facts` are generated *before* `sufficient` (or derive sufficiency deterministically from validated `supported_facts` vs `required_facts` + `missing_facts`) in a future Phase 2.1 iteration on `1706.03762`.
