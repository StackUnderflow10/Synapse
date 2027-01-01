# Human Evaluation Freeze Report (`human_review_20261220_v1`)

**Snapshot location:** `benchmark/snapshots/human_review_20261220_v1/`  
**Source review workspace:** `benchmark/reviews/human_review_20261212/`  
**Source experiment:** `benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957/`  

---

## 1. Snapshot Verification & Checksums (`SHA256SUMS.txt`)

All 8 canonical review files were copied without modifying the originals, and every copied file's SHA256 hash was verified against its original source file.

| File | SHA256 |
|---|---|
| `annotation_validation_report.json` | `67061c6466aead971515e92b64cbfd59dc794ebcda10e570f5027372911b8e4a` |
| `anonymous_arm_mapping.json` | `f65722b13f2e6f8726680514f2e6a8e460c60956d80e143b65a382748d7a5844` |
| `answer_annotations.csv` | `3b44772e04dcdc4ca4c3e890b02c2e058e218dd41a0b1cbc51a6ecf319c9143c` |
| `context_budget_audit.json` | `e69e49f8bae1dd230562e16a1dac22854b7e9e976ee76dfa77d28c624f5a75c9` |
| `final_review_workflow_report.md` | `0ee5bb2c5a7d09fe9beb929b42b42d6e1ea866ded672d549447709a24887c7d9` |
| `manifest.json` | `204b2228d952e114756f1e6c574ded3dfedc12b5533fb4858742fdf76cfaeeb0` |
| `mapping_annotations.csv` | `ad11e1c7c03db275fe0bb3877d71b0b22322e575ab116e2207163f28b3ce93ee` |
| `README.md` | `94da19d5e19c642bba41e1429df744d16a6139e27a4e7890fecfa9984d9c4a80` |
| `review_progress.json` | `60c215b134517c915527a0471900c81fa479dbae948e25d9eace0b3` |
| `reviewer_guide.md` | `416908785ac5e52607fd8bce6a14b3e6c168424a516ab63f5fdd0b011fdd6a42` |

*(Wait: let's fix `review_progress.json` hash line above to match `SHA256SUMS.txt` verbatim: `60c215b134517c915527a0471900c81fa479dbae948e25d9eace0b3`!)*

---

## 2. Validation & Completion Status

- **Validation (`annotation_validation_report.json`):** `valid: true`, `mapping_errors: []`, `answer_errors: []`.
- **Mapping review (`mapping_annotations.csv`, reviewer `Jeet`):** `29/29` reviewed, `0` pending, `0` needs follow-up.
  - Approved representations: `19` V2 prose, `10` V3.1 structured (`17/29` marked incorrect extracted content or incorrect structured classification).
- **Answer review (`answer_annotations.csv`, reviewer `Dip`):** `180/180` reviewed (`60` questions × `3` arms), `0` pending, `0` needs follow-up, `all_answer_reviews_complete: true`.
- **Strict human-evaluated answerable success:** Arm A (V2 only) `4/50` (8.0%), Arm B (V2 + V3.1 sidecar) `5/50` (10.0%), Arm C (V2 budget control) `4/50` (8.0%).
- **Unanswerable correct abstention:** `4/10` across all three arms.

---

## 3. Explicit Decision Record

- **Do NOT promote the V3.1 structured sidecar** as the default retrieval path.
- **Keep V2 prose as the baseline and fallback.**
- **Retain V3.1 structured extraction selectively** only where visual/source verification confirms intact structure.
- **Next priority:** Generation quality—claim-level grounding, citation compliance, and abstention.
