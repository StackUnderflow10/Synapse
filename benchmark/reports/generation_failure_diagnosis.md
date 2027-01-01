# Answer-Generation Failure Diagnosis (Read-Only Audit)

**Source experiment:** `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/`  
**Frozen human evaluation:** `benchmark/snapshots/human_review_20261220_v1/` (`29/29` mapping, `180/180` answer records; `valid: true`, `0` errors)  
**Model & frozen settings:** `qwen2.5:3b`, `QA_SYSTEM_PROMPT_v3`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`.

---

## 1. Executive Summary

1. **Primary bottleneck is generation & grounding, not retrieval:** Retrieval achieved `0.94` (`47/50`) eligible all-gold coverage across all three arms, yet strict human-evaluated answerable success (semantic correctness = `yes`, full evidence support = `yes`, correct citation = `yes`) was only **4/50 (8.0%)** for Arm A (V2 only), **5/50 (10.0%)** for Arm B (V2 + sidecar), and **4/50 (8.0%)** for Arm C (V2 budget control).
2. **Citation-format non-compliance blocks 66–70% of answerable outputs:** `35/50` (Arm A), `35/50` (Arm B), and `33/50` (Arm C) answerable outputs were rejected by the citation gate—almost exclusively because `qwen2.5:3b` omitted `[E#]` markers entirely (`0/35` malformed refs in A & B; `2/33` in C), including `4`, `2`, and `4` outputs judged `human_semantically_correct == yes`.
3. **Unsupported/fabricated claims occur despite retrieved gold evidence:** `36/50` (Arm A), `40/50` (Arm B), and `37/50` (Arm C) answerable outputs were marked `yes` or `partial` for unsupported/fabricated claims; **94–95%** of these (`34/36`, `38/40`, `34/37`) had complete eligible gold evidence in context.
4. **Abstention fails identically on 6/10 unanswerable questions:** All three arms correctly abstained on the same `4/10` questions and failed on the exact same `6/10` questions by generating uncited tangential/extrapolated prose.

---

## 2. Quantitative Failure Breakdown (60 Questions × 3 Arms = 180 Records)

| Category | Arm A (V2 Only) | Arm B (V2 + Sidecar) | Arm C (V2 Budget Control) |
|---|---:|---:|---:|
| **Answerable (N=50)** | | | |
| Strict Human Success | 4/50 (8.0%) | 5/50 (10.0%) | 4/50 (8.0%) |
| Gate: Answered with Citations | 10/50 | 13/50 | 12/50 |
| Gate: Rejected Missing Citations | 35/50 | 35/50 | 33/50 |
| Gate: Model Explicitly Abstained | 5/50 | 2/50 | 5/50 |
| Rejected w/ Malformed Ref | 0/35 | 0/35 | 2/33 |
| Rejected but Semantically `yes` / `partial` | 4 / 5 | 2 / 5 | 4 / 6 |
| Unsupported/Fabricated (`yes` or `partial`) | 36/50 (34 w/ gold) | 40/50 (38 w/ gold) | 37/50 (34 w/ gold) |
| Numerical Claims Correct (`yes` / applicable) | 5/31 | 5/34 | 7/31 |
| Table Relationships Correct (`yes` / applicable) | 1/13 | 2/14 | 1/13 |
| **Unanswerable (N=10)** | | | |
| Human Correct Abstention | 4/10 | 4/10 | 4/10 |
| Failed (Uncited Substantive Answer) | 6/10 | 6/10 | 6/10 |

*(All `155` non-strict-win / failed-abstention records are cataloged in [generation_failure_cases.csv](file:///W:/Synapse/benchmark/reports/generation_failure_cases.csv).)*

---

## 3. Category-by-Category Diagnosis & Representative Examples

### A. Citation Compliance
- **Observed behavior:** Despite `QA_SYSTEM_PROMPT_v3` instructing inline `[E#]` citations per claim, `qwen2.5:3b` omitted `[E#]` tokens in `35/50` (A), `35/50` (B), and `31/33` (C) rejected outputs. Only `2/33` in Arm C used malformed reference strings.
- **Substantive answers lost to formatting:** `4` (A), `2` (B), and `4` (C) rejected outputs were marked `human_semantically_correct = yes` (e.g., prose definitions/summaries that answered the question accurately but lacked `[E#]`).
- **Root cause (high confidence):** `qwen2.5:3b` under free-text prompt instructions frequently reverts to uncited prose synthesis; the regex `[E#]` gate correctly blocks uncited outputs, exposing a prompt-following/structured-output failure rather than a gate bug.

### B. Claim-Level Grounding & Unsupported Claims
- **Observed behavior:** Even when complete eligible gold evidence was present (`94–95%` of unsupported cases), the model introduced unsupported claims, misattributed citations, or over-extrapolated.
- **Representative examples:**
  - `2111.08647_q02` (Arm A & Arm B): Semantic answer was `yes`, but `sup=partial`, `cit=no`, `unsup=yes`—the reviewer noted the model misread/misattributed cited evidence (`E2` in Arm A; `E4, E5` in Arm B).
  - `2111.08647_q05` (Arm A vs. Arm B): Arm A abstained (`abst=partial`) because V2's prose extraction of Equation (1) was OCR-corrupted; Arm B retrieved the verified V3.1 structured equation (`E9`) and achieved `sem=partial, sup=partial, cit=partial, num=yes` (an extraction-quality vs. generation-completeness boundary).

### C. Abstention
- **Observed behavior:** All three arms succeeded on `2111.08647_q13` (note: Arm A appended trailing citations, classified `abstention_with_trailing_citations`), `2111.08647_q14`, `2402.01149_q14`, and `2402.02998_q09`, and failed identically on `2212.10535_q13`, `2212.10535_q14`, `2305.13062_q08`, `2402.01149_q13`, `2402.02998_q08`, and `2402.02998_q10`.
- **Example (`2212.10535_q13`):** Across all 3 arms, the model did not abstain (`abst=no`), instead producing an uncited tangential summary of related paper text (`rejected_missing_citations` by the gate, **not** a clean model abstention).
- **Root cause (high confidence):** When topically related passages exist in the 8–10 retrieved chunks, `qwen2.5:3b` summarizes related facts instead of checking whether the specific target premise/metric is actually present.

### D. Numerical & Table Correctness
- **Observed behavior:** Applicable numerical correctness was `5/31` (Arm A), `5/34` (Arm B), and `7/31` (Arm C); table relationship correctness was `1/13` (A), `2/14` (B), and `1/13` (C).
- **Representative examples:**
  - `2212.10535_q03` (Arm A & Arm B): `sem=no, num=no, tbl=no, unsup=yes`, rejected for missing citations; raw output gave incorrect numerical/table claims against the source PDF.
  - `2305.13062_q06` (*Antoine Salamin*): Despite V2 prose `2305.13062_v2_chunk_15` being present and eligible in both Arm A and Arm B, both arms failed (`sem=no, num=no, unsup=yes`, `rejected_missing_citations`)—a generation interpretation failure rather than a retrieval failure.
  - `2111.08647_q03` (Arm B's sole strict win over A & C): Arm B cited `[E9]` (`2111.08647_v3_1_struct_1`, verified Table 1) and accurately paired `CIC` (`10000` train, `118` classes), `IFLYTEK` (`12133` train, `119` classes), and `TNEWS` (`53360` train, `15` classes).

### E. Cross-Arm Question-Paired Comparison (`N=50` Answerable, `N=10` Unanswerable)
- All strict successes came exclusively from paper `2111.08647` (`q01`, `q04`, `q09`, `q10` in all 3 arms; `q03` in Arm B only). Zero strict wins occurred on `2212.10535`, `2305.13062`, `2402.01149`, or `2402.02998`.
- **Context-budget limitation:** Per `context_budget_audit.json`, `exact_tokenizer_available=false` (`lexical_subword_proxy_v1` used), and `19/60` questions fell outside ±5% tolerance (`arm_b_target=3552.0` vs. `arm_c_actual=3395.4`). Arm C is budget-targeted, not strictly token-matched.

---

## 4. What Cannot Be Determined From Existing Artifacts
1. **Inter-rater reliability:** `Jeet` reviewed all 29 mapping records and `Dip` reviewed all 180 answer records with no overlapping items.
2. **General V3.1 extraction error rate:** The 29 mapping records are a targeted high-risk subset (`17/29` incorrect), not a random sample.
3. **Exact model-token parity:** Without the local `Qwen/Qwen2.5-3B-Instruct` tokenizer, exact token equivalence between Arm B and Arm C cannot be verified.
4. **Model-capacity vs. decoding-structure attribution:** Because only `qwen2.5:3b` with free-text prompting was run, we cannot separate small-model capacity limits from free-text schema non-compliance without a controlled single-variable experiment.

---

## 5. Proposed Experimental Plan for the Next Phase

1. **Fix V2 retrieval as the constant baseline:** Keep V2 Hybrid RRF@8 (`arm_a_v2_only`) fixed; do not introduce V3.1 sidecar changes until generation is reliable.
2. **Experiment 1 — Structured Claim-and-Citation Output (1 variable: output schema):**
   - Compare free-text `QA_SYSTEM_PROMPT_v3` vs. constrained JSON schema output (`claims: [{text, evidence_ids}]`, `abstain: bool`) on `qwen2.5:3b` with identical V2 contexts and decoding parameters.
   - **Primary metrics & pass/fail criteria:** Citation-compliance rate (`>= 85%` vs. `20%` baseline), zero invalid `[E#]` IDs, and no regression in unanswerable abstention (`>= 4/10`).
3. **Experiment 2 — Post-Generation Claim-Level Grounding / Abstention Gate (1 variable: verification/abstention step):**
   - Test an explicit premise-check / claim-level evidence verification step (note: heuristic checks remain distinct from human semantic entailment).
   - **Primary metrics & pass/fail criteria:** Human-evaluated strict answerable success (`> 30%` vs. `8%` baseline), unsupported-claim rate (`< 30%` vs. `72%`), and unanswerable clean abstention (`>= 8/10` vs. `4/10`).
4. **Human Evaluation Protocol:** Include a small dual-reviewed subset (e.g., 20 questions scored independently by two reviewers) to measure inter-rater agreement before any architecture-promotion decision.
