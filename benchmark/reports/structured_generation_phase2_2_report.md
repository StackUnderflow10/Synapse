# Structured Generation Phase 2.2 Report: Deterministic Fact Coverage

**Development paper:** `1706.03762` (*Attention Is All You Need*, `data/papers/1706.03762.pdf`)  
**Output directory:** `benchmark/outputs/dev_structured_gen_phase2_2_1706_03762_20261230_161212/`  
**Model & fixed decoding:** `qwen2.5:3b`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`  
**Retrieval:** Fixed V2 Hybrid RRF@8 (`10` answerable, `4` unanswerable development questions).

---

## 1. Phase 2.2 Changes (`debug/structured_generation/`)

- **Schema (`schema.py`):** Simplified to `EvidenceSufficiencyAssessmentV2_2` containing only `required_facts`, `supported_facts`, and `reason`—removing both `sufficient` and `missing_fact_ids` from model output.
- **Prompt (`prompts.py`):** `SUFFICIENCY_ASSESSMENT_PROMPT_v2_2` (SHA256: `70018748c07d0798626a1932a070476cbf2c1e63571d834775e28a85d4f3908a`).
- **Deterministic Coverage Validator (`validator.py`):** `validate_sufficiency_assessment_v2_2()` validates unique `fact_id`s, valid `fact_id` and `evidence_id` references, exact NUL-sanitized substring quotations, derives `derived_missing_fact_ids` by set difference, and passes Stage A only when every required fact is covered (`derived_missing_fact_ids == []`). Semantic entailment remains `"unverified_exact_quote_only"`.
- **Unit Tests (`tests/test_structured_generation_phase2_2.py`):** All **16/16** tests across Phases 1–2.2 passed.

---

## 2. Phase 1 vs. Phase 2.2 Development Comparison (14 Questions)

| Metric | Arm A: Phase 1 Single-Stage | Arm B: Phase 2.2 Deterministic Coverage | Target |
|---|---:|---:|---|
| **Answerable (N = 10)** | | | |
| Stage A JSON / Schema Valid | N/A | **10 / 10** | — |
| Stage A Passed | N/A | **8 / 10** | `>= 8/10` (**Met**) |
| Exact Quote Validation (Approved) | N/A | **100%** (`8/8` passed) | `100%` (**Met**) |
| Answered w/ Valid Citations | 10 / 10 | **7 / 10** (`1706_q06` Stage B abstained) | — |
| Placeholder Echoes | 1 / 10 (`1706_q01`) | **0 / 10** | `0` (**Met**) |
| Unknown Evidence / Fact IDs Accepted | 0 | **0** | `0` (**Met**) |
| Mean Latency (s) | 2.17s | 3.38s (`47.29s` total) | — |
| **Unanswerable (N = 4)** | | | |
| Stage A JSON / Schema Valid | N/A | **4 / 4** | — |
| Stage A False-Positive Passes | N/A | **0 / 4** | `0/4` (**Met**) |
| Correctly Abstained | 0 / 4 | **4 / 4** | `4/4` (**Met**) |
| Hallucinations w/ Valid Cites | 4 / 4 | **0 / 4** | `0/4` (**Met**) |

---

## 3. Manual Inspection of All 14 Cases & Spotlight Questions

- **`1706_q01`, `q03`, `q04`, `q07`, `q08` (Answerable — accurate Stage A & Stage B):**
  - `1706_q03`: Stage A covered `F1` (8 parallel heads) and `F2` (`dk = dv = dmodel/h = 64`) in `E1` (`100%` quote match). Stage B rendered: *"The base Transformer model uses 8 parallel attention heads [E1]. For each of the 8 parallel attention layers, dk = dv = dmodel/h = 64 [E1]."*
- **`1706_q02` & `1706_q10` (Answerable — Stage A rejected on exact equation substring):**
  - `1706_q02`: `qwen2.5:3b` copied `softmax(QKT √dk )V` with altered PDF equation spacing/glyphs, failing exact substring matching against `E2` (`q_rate: 0.0`).
- **`1706_q05` (Answerable — partial Stage A / Stage B mismatch):**
  - Stage A listed only the GPU count (`8 NVIDIA P100 GPUs` in `E1`), omitting training duration; Stage B answered `"12 hours"` and `"0.4 seconds"` from `E1` while omitting the GPU count!
- **`1706_q06` (Answerable — Stage A passed, Stage B abstained):**
  - Stage A approved `E1` via prose mentioning `WMT 2014 English-to-German`, and Stage B conservatively abstained.
- **`1706_q09` (Answerable — semantic error despite valid quote):**
  - Stage A passed (`1.0` quote match), but Stage B misattributed `0.3` dropout to the base model (`E2`).
- **`1706_q13` (Llama-3) & `1706_q14` (Carbon footprint) (Unanswerable — clean abstentions):**
  - Both listed the target entity fact (`F1`), returned `supported_facts: []`, and failed closed via `derived_missing_fact_ids: ['F1']`.
- **`1706_q11` (ImageNet) & `1706_q12` (RoPE) (Unanswerable — rejected by validator):**
  - `1706_q11` failed closed via `derived_missing_fact_ids: ['F1']`.
  - On `1706_q12`, `qwen2.5:3b` attached a real positional-encoding quote under `F1` (RoPE!) that was an exact substring of the paper even though RoPE is absent—and only failed on `support_2` (`quote not exact substring of E3`). This confirms that **exact substring matching alone is not semantic evidence support**.

---

## 4. Conclusion

All Phase 2.2 development targets on `1706.03762` were met (`8/10` answerable Stage A passes, `4/4` unanswerable abstentions, `100%` exact quote validation for approved evidence, `0` unknown IDs, `0` placeholder echoes). However, `1706_q05`, `1706_q09`, and `1706_q12` show that Stage B faithfulness and semantic entity/fact entailment remain distinct from exact-substring coverage. Stopped here as instructed without starting Phase 2.3 or Phase 3.
