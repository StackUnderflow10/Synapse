# Structured Claim-and-Evidence Generation Architecture

## 1. Overview & Feature Flag

Synapse includes an experimental two-stage structured QA pipeline (`app/generation/structured_qa.py`) gated behind the `SYNAPSE_STRUCTURED_QA_ENABLED` environment variable in `app/config.py`:

- **Default (`SYNAPSE_STRUCTURED_QA_ENABLED=false`):** `ResearchQA.answer()` executes the existing free-text `QA_SYSTEM_PROMPT` path with zero extra LLM calls and identical citation behavior.
- **Enabled (`SYNAPSE_STRUCTURED_QA_ENABLED=true`):** `ResearchQA.answer()` delegates to `run_structured_qa_pipeline(question, passages, self.llm)`, returning the exact same `QAResponse` API schema (`answer`, `citations`, `insufficient_evidence`, `citation_errors`).

To switch back to the existing free-text path, unset `SYNAPSE_STRUCTURED_QA_ENABLED` or set `SYNAPSE_STRUCTURED_QA_ENABLED=false`.

---

## 2. Pipeline Flow

```text
V2 Retrieval (ResearchQA.retriever.retrieve)
    ↓
Evidence Map Construction & NUL-Byte Sanitization (`\x00` stripped)
    ↓
Stage A: Required Facts & Verbatim Quotations (`SUFFICIENCY_ASSESSMENT_PROMPT_v2_2`)
    ↓
Application-Side Deterministic Fact Coverage Validation
    ├─ Any error / uncovered fact_id / non-substring quote → Fail Closed (`INSUFFICIENT_EVIDENCE_RESPONSE`)
    └─ All required facts covered → Approved Evidence IDs
         ↓
Stage B: Structured Claim Generation (`STRUCTURED_QA_SYSTEM_PROMPT_v2`, approved EIDs only)
    ↓
Backend Evidence-ID Validation & Programmatic `[E#]` Rendering
    └─ `QAResponse` (backward-compatible)
```

---

## 3. Validation Stages & Failure Behavior

1. **Stage A (`validate_sufficiency_assessment`):**
   - Validates JSON against `EvidenceSufficiencyAssessment` (`required_facts`, `supported_facts`, `reason`).
   - Enforces unique `fact_id`s, valid `fact_id` and `evidence_id` references, and exact character-for-character substring matching against NUL-sanitized passage text.
   - Derives missing facts via set difference (`req_ids - covered_fact_ids`).
2. **Stage B (`validate_and_render_structured_answer`):**
   - Restricts `evidence_ids` strictly to Stage A's `approved_evidence_ids`.
   - Rejects embedded `[E#]` or invented `[1]` strings inside `statement`, empty `evidence_ids`, or duplicate `evidence_ids` per claim.
   - Renders `[E#]` markers programmatically from validated IDs.
3. **Fail-Closed Policy:** Any malformed JSON, schema error, validation failure, or LLM exception returns `INSUFFICIENT_EVIDENCE_RESPONSE` (`insufficient_evidence=True`). The pipeline **never** falls back to unverified free-text generation after a structured-path failure.

---

## 4. Known Limitations

- **Exact quotation matching ≠ semantic entailment:** Stage A verifies that a quoted string exists verbatim in the cited passage, not that it semantically proves the claim or matches the requested entity (e.g. `1706_q12` RoPE vs. general positional encodings).
- **Equation formatting sensitivity:** Exact substring matching can reject valid answers when PDF extraction alters mathematical symbols or spacing.
- **Latency:** Two-stage generation adds a Stage A LLM call when evidence passes sufficiency.
