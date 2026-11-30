# Frozen Pre-Registration: Multi-Paper Gate 1 & Gate 2 Benchmark (`05_frozen_preregistration.md`)

**Freeze Rule:** No parameter, threshold, prompt, or routing rule in this document may be modified after benchmark questions and gold annotations are created.

---

## 1. Benchmark & Annotation Constraints
- **Corpus:** `5` held-out arXiv CS/ML papers (`0` overlap with `1706.03762`), chunked via existing `PaperChunker` (`CHUNK_SIZE=500`, `CHUNK_OVERLAP=75` words) + `SectionParser`.
- **Sample Size:** `n >= 40` questions (target `60`), including `>= 4` unanswerable questions for abstention.
- **Gold Protocol:** Sentence-unit level (`direct` vs `supporting`), authored **before** viewing any retrieval or model output. Self-consistency re-annotation of `10` questions after `>= 7` days (target Cohen's $\kappa \ge 0.80$). Gold files never imported by `app/`.

## 2. Gate 1 — Chunk Candidate Generation (Offline, No LLM)
- **Methods:** `Dense` (`BAAI/bge-small-en-v1.5`, `normalize_embeddings=True`, `max_seq_length=512`, query prefix `"Represent this sentence for searching relevant passages: "`), `BM25` (`BM25Okapi`, `k1=1.5`, `b=0.75`, tokenizer `re.findall(r"[a-z0-9]+", text.lower())`), `Hybrid RRF` (`k_rrf = 60`).
- **Cutoffs:** `k ∈ {5, 8, 10}` (plus `MRR`, `R@1`, `R@3`).
- **Acceptance Thresholds:** `Hybrid RRF @ 8` achieves `All-Gold Chunk Recall >= 0.90` AND beats `Dense @ 5` by `>= +0.08` (1,000-resample paired bootstrap lower 95% CI `> 0`).
- **Statistical interpretation:** The <= 0.05 recall-gap criterion
  is an operational acceptance threshold based on observed point
  estimates. It is not a statistical equivalence or non-inferiority
  margin, and passing it does not establish parity within +/- 0.05.
  At n=40, the estimated MDE of 0.09 to 0.11 assumes paired SD of
  0.20 to 0.25. Actual detectable differences may be larger if
  observed variability is higher. Failure to detect a difference
  must not be interpreted as evidence of equivalence.

## 3. Gate 2 — Unit Selection & Expansion at Matched Budget
- **Candidate Pool:** Winning Gate-1 chunk pool (`Hybrid RRF @ 8`, or `@ 10` if `@ 8 < 0.90`).
- **Segmentation & Prefix:** `segment_chunk_structured` (evidence units only); prefix format `"Section: {subsection or section} | Prev: {prev_unit_text} | Unit: {unit_text} | Next: {next_unit_text}"`.
- **Expansion:** `expand_structured_units(..., window_size=1)` (same `block_id`, same `subsection`, excluding unselected captions).
- **Budget:** Matched post-expansion unit count `N_budget(q)` (matched to Arm `(d)` output size per question, or fixed `k_post` cap if Arm `(d)` is not run on a subset).
- **Arms:**
  - **(a)** `RRF_prefix + win-1` (`k_rrf = 60`)
  - **(b)** `BAAI/bge-reranker-base + win-1` (scoring `(question, prefixed_text)`)
  - **(c)** `BAAI/bge-reranker-base + 04a_multitarget_spec.md routing + win-1` (unchanged from `docs/review/04a_multitarget_spec.md`)
  - **(d)** `Qwen single-stage` (`qwen2.5:3b` via Ollama, `EXTRACTIVE_SYSTEM_PROMPT`, `temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`, `num_ctx=4096`) + `win-1` — **live Qwen permitted for Arm (d) only**.
- **Metrics (both Precision & Recall required for every arm):**
  - Selection `unit_P` / `unit_R` (`direct` gold)
  - Post-expansion `unit_P` / `unit_R` and `span_P` / `span_R` (`direct + supporting` gold)
  - Abstention F1 on unanswerable questions
- **Acceptance Thresholds:** Arm `(b)` or `(c)` passes if `Direct+Supporting Unit Recall >= 0.75` AND `Unit Precision >= 0.48` at matched budget, with `<= 0.05` recall gap vs Arm `(d)` (subject to `n=40` MDE `0.09`–`0.11` at `SD=0.20`–`0.25`).
