# Synapse Human Evidence Review Guide

## 1. Mapping Review (29 High-Risk Spans)
Compare the original PDF page (`full_page_image_path`) and crop (`crop_image_path`) against the V2 prose preview and V3.1 structured preview.
- **Allowed `human_decision_category`:**
  - `correct_structured_extraction`
  - `correct_prose_representation`
  - `incorrect_structured_classification`
  - `incorrect_extracted_content`
  - `ambiguous_source_evidence`
  - `unusable_visual_extraction`
  - `corrected_extracted_content` (must include corrected text in `human_corrected_content`)
- **Allowed `human_review_status`:** `reviewed` or `needs_followup`.
- **Required fields for `reviewed`:** `reviewer_identity`, `human_decision_category`, `human_approved_mapping`, `human_review_status`.

## 2. Answer Review (60 Questions x 3 Blinded Arms: X, Y, Z)
- Arms are anonymized per question (`X`, `Y`, `Z`) until all 180 records are reviewed.
- Inspect **raw model output**, **post-gate answer**, and each **`[E#]` evidence passage** before revealing `expected_answer`.
- **Distinguish citation-gate rejections from genuine model abstentions:** if the raw answer gave a substantive response without `[E#]` citations and was rejected by the gate, do NOT score it as a clean model abstention.
- **Allowed label values (`yes`, `no`, `partial`, `na`):**
  - `human_semantically_correct`
  - `human_fully_supported_by_cited_evidence`
  - `human_correct_citation`
  - `human_correct_page`
  - `human_numerical_claims_correct`
  - `human_table_relationships_correct`
  - `human_unsupported_or_fabricated_claims`
  - `human_correct_abstention`
- **Required fields for `reviewed`:** `reviewer_identity`, `human_review_status`, and all 8 `human_*` labels.
