# Structured Claim-and-Evidence Generation Prototype Report (Phase 1)

**Development paper:** `1706.03762` (*Attention Is All You Need*, `data/papers/1706.03762.pdf`)  
**Retrieval:** Fixed V2 Hybrid RRF@8 (`PDFParser` -> `SectionParserV2` -> `PaperChunkerV2`)  
**Model & decoding:** `qwen2.5:3b`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`  
**Confirmatory dataset:** Untouched and NOT used for tuning.

---

## 1. Prototype Architecture (`debug/structured_generation/`)

- **`schema.py`:** Defines `StructuredClaim` (`claim_id`, `statement`, `evidence_ids`, `confidence`) and `StructuredAnswer` (`abstain`, `abstention_reason`, `claims`), plus `sanitize_evidence_text()` (`\x00` NUL-byte stripping) and `build_evidence_map()`.
- **`prompts.py`:** Defines `STRUCTURED_QA_SYSTEM_PROMPT_v1` (SHA256: `209f020c99aa2962b6aa958920d0b52f0a3ca88467be6463967fcd1568001ac2`).
- **`validator.py`:** Enforces four independent checks:
  1. `json_valid`: Strict JSON + Pydantic schema validation (rejects `abstain=true` with non-empty `claims`).
  2. `evidence_ids_valid`: Rejects unknown, empty, or duplicate `evidence_ids`, and rejects embedded `[E#]` or invented `[1]` citation strings inside `statement`.
  3. `citation_rendering_valid`: Backend programmatically appends `[E#]` markers from validated `evidence_ids` and attaches passage metadata (`chunk_id`, `paper_id`, `page`, `section`, `evidence_type`).
  4. `semantic_support_status`: Explicitly remains `"unverified_requires_human_review"`.

---

## 2. Development Experiment Results on `1706.03762` (10 Answerable, 4 Unanswerable)

Two development runs were executed on `1706.03762` with identical V2 contexts:
- **Run 1 (`dev_structured_gen_1706_03762_20261223_202253`, `format="json"`):** Arm B failed `14/14` (`schema_validation_error: 1 error(s)`) because `qwen2.5:3b` omitted the `confidence` field without schema-constrained decoding.
- **Run 2 (`dev_structured_gen_1706_03762_20261223_202544`, `format=StructuredAnswer.model_json_schema()`):**

| Metric | Arm A: Free-Text (`QA_SYSTEM_PROMPT_v3`) | Arm B: Structured JSON (`format=schema`) |
|---|---:|---:|
| **Answerable (N = 10)** | | |
| JSON / Schema Valid | N/A | **10 / 10** |
| Evidence-ID Membership Valid | 10 / 10 | **10 / 10** |
| Citation Rendering / Gate Passed | 10 / 10 | **10 / 10** |
| Total Claims / Without Evidence | N/A | 10 / 0 |
| Mean Latency (s) | 0.81s | 1.29s |
| **Unanswerable (N = 4)** | | |
| Explicit Abstention | **3 / 4** | **0 / 4** |
| Non-Abstention w/ Valid Citations | 1 / 4 (`1706_q12`) | **4 / 4** (all hallucinated!) |

---

## 3. Representative Successes and Failures

### Successes (Arm B)
- `1706_q06`: *"The big Transformer model achieved a BLEU score of 28.4 on WMT 2014 English-to-German translation [E5]."*
- `1706_q07`: *"The big Transformer model achieved a BLEU score of 41.8 on the WMT 2014 English-to-French translation task [E5] [E1]."*
- `1706_q10`: *"The per-layer computational complexity of self-attention is O(n^2 · d) compared to O(n · d^2) for recurrent layers [E2] [E3]."*

### Critical Failures (Arm B)
1. **Prompt placeholder echo (`1706_q01`):** Arm B output `"Concise atomic factual claim supported by the cited passage [E1] [E2]."`—copying the example text from `STRUCTURED_QA_SYSTEM_PROMPT_v1`.
2. **Abstention collapse under schema-constrained JSON (`1706_q11`–`1706_q14`):** While Arm A abstained cleanly on `3/4` unanswerable questions (`1706_q11`, `1706_q13`, `1706_q14`), Arm B abstained on **0/4** and fabricated plausible-sounding claims with valid `[E#]` IDs:
   - `1706_q11` (ImageNet): *"ImageNet Top-1 accuracy did not improve with Transformer architecture [E6]."*
   - `1706_q13` (Llama-3): *"Llama-3 reported a parameter count and context window of 64 for dk, dv, and h [E1] [E7]."*
   - `1706_q14` (carbon footprint): *"The carbon footprint in kg CO2eq reported for training the Transformer was 3.5 days [E4]."*

---

## 4. Remaining Limitations & Recommended Next Experiment

1. **Schema compliance ≠ semantic grounding:** Schema-constrained decoding eliminated missing-citation rejections (`10/10`) and guaranteed `100%` valid evidence-ID references, but **severely degraded abstention** (`0/4` vs. `3/4`) and allowed fabricated claims (`1706_q11`–`1706_q14`) and placeholder echoing (`1706_q01`) to pass structural validation.
2. **Next Development Experiment (Phase 2, still on `1706.03762`):**
   - **Variable 1:** Remove the placeholder example string from `STRUCTURED_QA_SYSTEM_PROMPT_v1` (replace with a concrete non-echoable or abstention-first instruction) and test a **two-step abstention-first / premise-check** before structured claim generation, keeping V2 retrieval and `qwen2.5:3b` fixed.
   - Human-review all generated claims in [human_review_claims.csv](file:///W:/Synapse/benchmark/outputs/dev_structured_gen_1706_03762_20261223_202544/human_review_claims.csv) before moving to any held-out confirmatory set.
