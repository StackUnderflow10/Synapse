# Phase 1: Ground Truth From the Repository

## 1. Actual Pipeline vs. Stated Description

### Production Pipeline (`app/`)
1. **PDF extraction & section organization:** `SectionParser.organize` ([CODE: app/ingestion/section_parser.py:80-113]) groups page items into `{section, page, content}` blocks, normalizing known headings ([CODE: app/ingestion/section_parser.py:8-30]) and numbered top-level headings ([CODE: app/ingestion/section_parser.py:49-76]) while omitting heading lines from body content ([CODE: app/ingestion/section_parser.py:110-111]).
2. **Noise cleaning & chunking:** `PaperChunker.clean_extraction_noise` ([CODE: app/ingestion/chunker.py:9-44]) strips `<EOS>/<pad>` artifacts in `attention_visualizations` and `appendix`. `PaperChunker.chunk_text` ([CODE: app/ingestion/chunker.py:46-67]) splits on whitespace into `CHUNK_SIZE = 500` **words** with `CHUNK_OVERLAP = 75` **words** ([CODE: app/config.py:23-24]). `create_chunks` ([CODE: app/ingestion/chunker.py:71-120]) prepends `"Section: {section_name}\n\n{chunk}"` ([CODE: app/ingestion/chunker.py:95-97]).
3. **Embedding & Vector Store:** `EmbeddingService` ([CODE: app/retrieval/embeddings.py:5-29]) encodes documents and queries (with BGE query prefix `"Represent this sentence for searching relevant passages: "`) using `BAAI/bge-small-en-v1.5` ([CODE: app/config.py:17]) and `normalize_embeddings=True`. `PaperVectorStore` ([CODE: app/retrieval/vector_store.py:7-69]) stores and queries ChromaDB (`TOP_K = 5`, [CODE: app/config.py:20]).
4. **Retrieval & QA Generation:** `PaperRetriever.retrieve` ([CODE: app/retrieval/retriever.py:9-27]) returns top-`k` chunks directly from Chroma. `ResearchQA.answer` ([CODE: app/generation/qa.py:33-161]) formats those 5 chunks as `[E1]..[E5]` and calls `LLMService.generate` with `QA_SYSTEM_PROMPT` ([CODE: app/generation/prompts.py:7-104]), validating `[E\d+]` citations against `Citation` / `QAResponse` ([CODE: app/schemas/answer.py:4-24]).

### Discrepancies From Problem Statement
1. **Sentence segmentation, Qwen unit selection, and paragraph-aware expansion are NOT in `app/`:** `ResearchQA.answer` operates strictly at chunk level `[E1]..[E5]` ([CODE: app/generation/qa.py:48-76]). Lossless sentence segmentation (`segment_chunk_structured`, [CODE: debug/test_segmentation_and_attribution.py:97-120+]), Qwen evidence-unit selection, and `expand_structured_units` ([CODE: debug/run_post_segmentation_validation.py:31-80+]) exist only in `debug/` scripts and are not wired into `app/`.
2. **BM25 + RRF hybrid is NOT in `app/`:** `app/retrieval/hybrid.py` is `0` bytes. Evaluation scripts in `debug/` (`run_post_segmentation_validation.py`, `corrected_two_stage_experiment.py`, `requirement_aware_selection_experiment.py`) all use dense-only `PaperRetriever` (`top_k=5`) snapshots.
3. **`reranker.py` is empty:** `app/retrieval/reranker.py` is `0` bytes (not a cross-encoder or even a stub class). A standalone cross-encoder test (`BAAI/bge-reranker-base`) exists only in `debug/task9e_crossencoder.py` ([CODE: debug/task9e_crossencoder.py:1-60]).
4. **Empty evaluation & schema modules in `app/`:** `app/evaluation/answer_metrics.py`, `app/evaluation/retrieval_metrics.py`, `app/evaluation/run_evaluation.py`, `app/schemas/chunk.py`, `app/schemas/paper.py`, and `app/agents/*.py` are all `0` bytes; `app/evaluation/dataset.json` is `2` bytes (`{}`/`[]`). Only `app/evaluation/qa_evaluator.py` (an LLM-as-a-judge evaluator for `ResearchQA`) is implemented.

---

## 2. Retrieval, Reranker, and Chunk Token-Limit Audit

- **`hybrid.py`:** `0` bytes in `app/retrieval/hybrid.py`; unused in all evaluated runs.
- **`reranker.py`:** `0` bytes in `app/retrieval/reranker.py`; unused in all evaluated runs.
- **Chunk size, overlap, and BGE 512-token truncation:**
  - `CHUNK_SIZE = 500` and `CHUNK_OVERLAP = 75` ([CODE: app/config.py:23-24]) are **word counts**, not tokens (`text.split()`, [CODE: app/ingestion/chunker.py:48-65]), plus the prepended `"Section: {section_name}\n\n"` header.
  - Across the `26` stored chunks in `debug/stored_chunks_condition_B.json`, word counts range from `18` (`1706.03762_chunk_19`, `138` chars) to `502` (`1706.03762_chunk_7`, `3,096` chars) ([MEASURED: debug/stored_chunks_condition_B.json]).
  - `5` of `26` chunks (`19.2%`) exceed `380` words: `chunk_6` (`401` words, `2,536` chars), `chunk_7` (`502` words, `3,096` chars), `chunk_15` (`495` words, `2,990` chars), `chunk_21` (`431` words, `3,236` chars), and `chunk_22` (`449` words, `3,234` chars) ([MEASURED: debug/stored_chunks_condition_B.json]).
  - Because `BAAI/bge-small-en-v1.5` has a `512`-token max sequence length and technical prose with math/punctuation typically tokenizes at ~1.3–1.6 tokens/word, those `5` chunks are almost certainly truncated during embedding (`[HYPOTHESIS]`, unmeasured exact token counts in Phase 1 per Rule 2). Notably, `chunk_6` and `chunk_7` are gold chunks for `qa_02` and `qa_03`.

---

## 3. Evidence Precision/Recall Computation & Gold Leakage Audit

- **Gold storage:** `debug/qa_evaluation_draft.json` stores `10` examples (`qa_01`..`qa_10`), each with `question`, `reference_answer`, `supporting_evidence` (`[{chunk_id, paper_id, section, page, quote}]`), and `required_facts` ([MEASURED: debug/qa_evaluation_draft.json]).
- **Gold unit mapping (`get_gold_unit_ids_for_retrieved`):** ([CODE: debug/run_selector_precision_audit.py:16-56])
  1. For each retrieved chunk in `top_k=5`, segments `chunk["document"]` with `segment_chunk_structured`.
  2. For each `ev` in `supporting_evidence`: if `ev["chunk_id"]` is not in the retrieved top-5, appends to `unretrieved_evidence` and **excludes it from `gold_unit_ids`**.
  3. Otherwise finds `q_start = chunk_doc.find(quote)` (`q_end = q_start + len(quote)`). Any segmented evidence unit `u` with non-empty character-span overlap (`not (u["end"] <= q_start or u["start"] >= q_end)`) is added to `gold_unit_ids`.
- **Precision/Recall formulas (`compute_set_metrics`):** ([CODE: debug/run_selector_precision_audit.py:59-84])
  - `unit_precision = len(relevant) / len(unit_ids)`
  - `unit_recall_within_retrieved = len(relevant) / len(gold_unit_ids)` — **denominator is retrieved gold units only, NOT all gold units in the paper.**
  - `gold_chunk_precision = len(selected_chunks & expected_set) / len(selected_chunks)`
  - `gold_chunk_recall = len(selected_chunks & expected_set) / len(expected_set)`
- **Boundary alignment:**
  - All `10` `supporting_evidence` quotes across `qa_01, qa_02, qa_03, qa_06, qa_10` are exact substrings (`find != -1`) of `debug/stored_chunks_condition_B.json` ([MEASURED: debug/qa_evaluation_draft.json + debug/stored_chunks_condition_B.json]).
  - **Partial-overlap & structural-split quirks:** In `qa_03`, `chunk_6`'s gold quote (`405` chars) cuts off mid-sentence at `"yielding dv-dimensional"` due to the 500-word chunk boundary ([MEASURED: debug/qa_evaluation_draft.json]). In `qa_06`, the second gold quote (`461` chars) begins with `"5.3 Optimizer We used the Adam optimizer..."` ([MEASURED: debug/qa_evaluation_draft.json]); `segment_chunk_structured` strips `"5.3 Optimizer"` into a structural `heading` item, leaving `"We used the Adam optimizer..."` as `E4.S12`.
- **Gold leakage check:**
  - Production `app/` never references `qa_evaluation_draft.json` or `gold_queries.json` ([CODE: app/generation/qa.py:1-161], [CODE: app/retrieval/retriever.py:1-27]).
  - `app/evaluation/qa_evaluator.py` passes only `question` to `ResearchQA.answer`, and uses `required_facts` only post-hoc in `JUDGE_SYSTEM_PROMPT` ([CODE: app/evaluation/qa_evaluator.py:25-43]).
  - `debug/` scripts (`run_selector_precision_audit.py`, `corrected_two_stage_experiment.py`, `requirement_aware_selection_experiment.py`) load `qa_evaluation_draft.json` in `main()` and use `supporting_evidence` / `expected_chunks` strictly post-hoc for metric calculation; prompts receive only `question` and retrieved chunk text. **No runtime gold leakage found.**

---

## 4. Reliability Audit of Gold Annotations (`n = 5`)

| Question | Retrieved Gold Units | Unretrieved Gold Chunks | Gold Quote Meaning | Ambiguity / Issues |
| :--- | :---: | :---: | :--- | :--- |
| `qa_01` | `10` (`E1.S3..E1.S12` in `chunk_5`) | `0` | Direct support (`supporting_evidence` block) | Single contiguous `1,121`-char block covering encoder/decoder stack (`chunk_5`); clean. |
| `qa_02` | `2` (`E1.S13, E1.S14` in `chunk_6`) | `0` | Direct support | `229`-char span (`2` sentences); unambiguous, but very small denominator (`2` units). |
| `qa_03` | `6` (`E4.S15, E4.S16` in `chunk_6`; `E1.S3, E1.S4, E1.S6, E1.S7` in `chunk_7`) | `0` | Direct support | `chunk_6` quote truncated mid-sentence at chunk boundary; `E1.S5` in `chunk_7` is excluded from gold (`E1.S3, S4, S6, S7` selected by span). |
| `qa_06` | `6` (`E4.S2..S4, E4.S12..S14` in `chunk_12`) | `0` | Direct support | Two separate quotes in `chunk_12` (`398` + `461` chars); second quote includes inline heading `"5.3 Optimizer"`. |
| `qa_10` | `5` (`E2.S1, E2.S2` in `chunk_23`; `E1.S1..S3` in `chunk_25`) | `1` (`chunk_24`, Fig. 4) | Direct support (captions) | `chunk_24` (Figure 4 caption, `266` chars) is absent from `top_k=5`, so `unit_recall_within_retrieved` scores `5` units instead of all Figure 3/4/5 units. |

Across all 5 questions, `supporting_evidence` represents **directly supporting** spans (not merely topically related passages). However, `n = 5` with `2` to `10` gold units per question gives coarse, high-variance unit-level precision/recall.

---

## 5. Comparability & Confounds Across Evaluated Approaches

The three evaluated approaches—**A** (single-stage + expansion, `debug/selector_precision_audit.json`), **B** (corrected two-stage + expansion, `debug/corrected_two_stage_results.json`), and **C** (requirement-aware two-stage + expansion, `debug/requirement_aware_selection_results.json`)—were compared on:
- **Identical `top_k=5` candidate sets:** Both B and C load `retrieved_passages` directly from `debug/post_segmentation_validation.json` ([MEASURED: debug/post_segmentation_validation.json], [CODE: debug/corrected_two_stage_experiment.py]).
- **Identical segmentation & expansion:** All three use `segment_chunk_structured` and `expand_structured_units(..., window_size=1)` ([CODE: debug/run_post_segmentation_validation.py:31-80]).
- **Identical gold-unit mapping:** All three use `get_gold_unit_ids_for_retrieved` against `debug/qa_evaluation_draft.json`.
- **Remaining confounds / limitations:**
  1. **Prompt & ID-namespace changes:** A uses `E#.S#` in 1 call; B uses `CHUNK_01..05` then `UNIT_001..` in 2 calls; C adds requirement decomposition + deterministic union retention in Stage 1.
  2. **Non-determinism / single-seed sample:** Each condition reflects a single live run (`n=5`) with `qwen2.5:3b`; variance across runs is unmeasured.
  3. **Recall denominator:** `unit_recall_within_retrieved` masks `qa_10` Figure 4 (`chunk_24`) retrieval failure across all three conditions.
