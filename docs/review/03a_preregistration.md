# Phase 3 Pre-Registration (`03a_preregistration.md`)

**Status:** Pre-registered prior to running any Phase 3 computation. All hyperparameters below are fixed to standard defaults and will NOT be tuned on the `5` QA questions.

**Dev / In-Sample Notice:** All `5` QA questions (`qa_01`, `qa_02`, `qa_03`, `qa_06`, `qa_10`) are **in-sample / dev** examples:
- `qa_01` directly drove window-1 context expansion (`test_context_expansion.py`) and caption exclusion (`test_paragraph_context_expansion.py`).
- `qa_01`, `qa_02`, `qa_10` directly drove inline numbered heading splitting and Figure `N` attribution (`test_segmentation_and_attribution.py`).
- `qa_06` and `qa_10` directly drove the negative rules in `corrected_two_stage_experiment.py` (`STAGE1_SYSTEM_PROMPT` Rules 3–4 explicitly cite dropout/regularization vs. datasets/optimizer/LR schedule and Figures 3, 4, 5 / missing Figure 4).

---

## Fixed Hyperparameters

1. **Candidate Pools (Chunk Level):**
   - `k_pool ∈ {5, 10, 26}` over the `26` chunks in `debug/stored_chunks_condition_B.json`.
   - `k_pool = 5` uses the exact retrieved passages from `debug/post_segmentation_validation.json` for direct comparability with Approaches A, B, and C.
   - `k_pool = 10` and `k_pool = 26` use `BAAI/bge-small-en-v1.5` cosine similarity with `EMBEDDING_MODEL` query prefix.

2. **Segmentation:**
   - `segment_chunk_structured` from `debug/test_segmentation_and_attribution.py` (evidence units only: `prose`, `figure_caption`, `table_caption`; structural `metadata_header` and `heading` excluded from rankable units).

3. **BM25 (Chunk & Sentence Level):**
   - `rank_bm25.BM25Okapi` with default parameters (`k1 = 1.5`, `b = 0.75`).
   - Tokenizer: `re.findall(r"[a-z0-9]+", text.lower())`.

4. **Dense Embedding (Chunk & Sentence Level):**
   - Model: `BAAI/bge-small-en-v1.5` (`normalize_embeddings=True`, `max_seq_length=512`), query prefix `"Represent this sentence for searching relevant passages: "`.
   - **Bare unit text:** `u["text"]`.
   - **Contextual-prefixed unit text:** `f"Section: {u['subsection'] or u['section']} | Prev: {prev_text} | Unit: {u['text']} | Next: {next_text}"`, where `prev_text` and `next_text` are the immediately adjacent evidence units in the same chunk (`""` at chunk boundaries).

5. **Hybrid RRF (Chunk & Sentence Level):**
   - Standard Reciprocal Rank Fusion with fixed constant `k_rrf = 60`:
     $$\text{RRF}(u) = \frac{1}{60 + r_{\text{BM25}}(u)} + \frac{1}{60 + r_{\text{Dense}}(u)}$$

6. **Evaluation Cutoffs & Output-Size Budgets:**
   - **Chunk-level metrics:** `R@1`, `R@3`, `R@5`, `R@10`, `MRR` on `debug/gold_queries.json` (`n = 10`) and the `5` QA questions (`n = 5`, gold = chunk containing any `supporting_evidence` quote).
   - **Sentence-level ranker cutoffs:** `k ∈ {5, 10, 15}`.
   - **Matched output-size budget:** `k = N_A(q)`, where `N_A(q)` is the exact post-expansion unit count of Approach A (`qa_01=11`, `qa_02=5`, `qa_03=6`, `qa_06=18`, `qa_10=11`; total `51` units).
   - **Expansion reference (where applicable):** `window_size = 1` (`expand_structured_units`).

7. **Metrics:**
   - **Unit-level P/R:** Exact set overlap against corpus-wide gold units (`33` total across `5` questions: `qa_01=10, qa_02=2, qa_03=6, qa_06=6, qa_10=9`).
   - **Span-level (character-overlap) P/R:** Merged `[start, end)` character intervals per `chunk_id` in `stored_chunks_condition_B.json`, comparing selected unit intervals against gold `supporting_evidence` quote intervals.
