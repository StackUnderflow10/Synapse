# Frozen Human Evaluation Snapshot (`human_review_20261220_v1`)

## Source Experiment
- **Experiment directory:** `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/`
- **Review workspace:** `benchmark/reviews/human_review_20261212/`
- **Model & decoding:** `qwen2.5:3b`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`
- **Prompt:** `QA_SYSTEM_PROMPT_v3`

## Compared Arms (60 Frozen Questions: 50 Answerable, 10 Unanswerable)
- **Arm A (`arm_a_v2_only`):** Top-8 V2 Hybrid RRF prose chunks.
- **Arm B (`arm_b_v2_sidecar`):** Top-8 V2 prose chunks + up to 2 fail-closed V3.1-Enriched structured sidecar chunks (`evidence_text` only).
- **Arm C (`arm_c_v2_budget_control`):** V2-only expanded-context control targeted to Arm B's per-question context budget using `lexical_subword_proxy_v1` (within ±5% on `41/60` questions; `19/60` outside due to ~500-word chunk granularity).

## Human Review Process & Completion
- **Mapping review:** `29/29` high-risk gold spans reviewed (`Jeet`), `0` pending, `0` errors. Approved representations: `19` V2 prose, `10` V3.1 structured (`17/29` marked incorrect extracted content or incorrect structured classification).
- **Answer review:** `180/180` blinded records (`X`/`Y`/`Z` per question) reviewed (`Dip`), `0` pending, `0` errors.

## Principal Findings & Final Decision
- **Strict human-evaluated answerable success** (semantically correct = `yes`, fully supported = `yes`, correct citation = `yes`):
  - Arm A (V2 only): **4/50 (8.0%)**
  - Arm B (V2 + V3.1 sidecar): **5/50 (10.0%)**
  - Arm C (V2 budget control): **4/50 (8.0%)**
- **Unanswerable correct abstention:** **4/10** across all three arms (`6/10` failures per arm).
- **Final Decision:** **Do NOT promote the V3.1 structured sidecar** as the default retrieval path. Keep V2 prose as the baseline and fallback, retain structured extraction selectively only where verified, and prioritize answer-generation quality (claim-level grounding, citation compliance, and abstention).

## Limitations
- Small answerable sample (`50` questions; 1-question strict difference between Arm B and Arm A/C).
- Single reviewer per queue (`Jeet` on mapping, `Dip` on answers); no inter-rater agreement computable.
- Targeted high-risk mapping sample (`29` spans), not a random sample of all V3.1 extractions.
- Approximate context counting (`lexical_subword_proxy_v1`, not exact `qwen2.5:3b` tokenizer; `19/60` questions outside ±5% tolerance).
