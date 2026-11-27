# Retrieval Diagnosis Report — Synapse

**Paper under test:** "Attention Is All You Need" (1706.03762)  
**Date:** 2026-11-17  
**Packages installed for debugging:** `rank_bm25` (via pip into the existing venv)

---

## 1. Pipeline Summary (Task 1)

The ingestion pipeline in `scripts/ingest_paper.py` works as follows:

1. **PDF download** — `ArxivClient.download_paper()` fetches the PDF to `data/papers/{id}.pdf`.

2. **PDF parsing** — `PDFParser.parse()` ([pdf_parser.py L7–L59](file:///W:/Synapse/app/ingestion/pdf_parser.py#L7-L59)) uses PyMuPDF's `page.get_text("dict")` to iterate over every block → line → span. Image blocks are skipped. Each text line records: the concatenated span text, the max font size across spans, and whether any span is bold (flag bit 16). Output: a list of `{page, content: [{text, font_size, bold}]}`.

3. **Section detection** — `SectionParser.organize()` ([section_parser.py L76–L109](file:///W:/Synapse/app/ingestion/section_parser.py#L76-L109)) walks every text item across all pages. `detect_section()` checks:
   - Exact match against `KNOWN_HEADINGS` (e.g., `"abstract"`, `"references"`) — unnumbered.
   - Regex `^\d+\s*[.]?\s+(.+)$` for numbered headings, requiring bold or font_size ≥ 11.5, and length ≤ 80.
   - If no heading detected → `None` → current section label carries forward.
   
   The organizer groups text into section entries split on (section-label change OR page change). **Heading text itself is excluded** from the body content (line 106: `if not detected:`).

4. **Chunking** — `PaperChunker.create_chunks()` ([chunker.py L29–L66](file:///W:/Synapse/app/ingestion/chunker.py#L29-L66)) splits each section entry's text by **word count** with `CHUNK_SIZE = 500` words and `CHUNK_OVERLAP = 75` words. Chunk IDs are `{paper_id}_chunk_{global_index}`. Metadata: `paper_id`, `section`, `page`, `chunk_index` (local within section entry).

5. **Embedding & storage** — `PaperVectorStore.add_chunks()` ([vector_store.py L21–L53](file:///W:/Synapse/app/retrieval/vector_store.py#L21-L53)):
   - Documents are embedded via `EmbeddingService.embed_documents()` → `model.encode(texts, normalize_embeddings=True)`.
   - Queries are embedded via `embed_query()` → prepends `"Represent this sentence for searching relevant passages: "` → `model.encode(query, normalize_embeddings=True)`.
   - Chroma collection is created with `get_or_create_collection(name="research_papers")` — **no metadata is set**, meaning:
     - **`hnsw:space` defaults to `"l2"`** (squared L2 distance).
   - Before upsert, it deletes existing chunks for the same `paper_id`.

> [!IMPORTANT]
> Because embeddings are L2-normalized (norm = 1.0), squared-L2 and cosine give identical rankings: $\text{L2}^2 = 2 - 2 \cos\theta$. So the missing `hnsw:space` setting is **not** a ranking bug — but it's still a code smell and should be explicitly set.

---

## 2. Index Dump (Task 2)

Full dump: [`debug/chunks_dump.csv`](file:///W:/Synapse/debug/chunks_dump.csv)

| Metric | Value |
|---|---|
| Stored chunk count | **26** |
| Regenerated chunk count | **26** |
| Stale/mismatched IDs | **None** |
| Collection metadata | `None` (no `hnsw:space` set) |

Chunk count matches — no stale data.

---

## 3. Hypothesis Verdicts

### H1: Abstract is missing, mislabeled, or badly extracted/chunked — ⚠️ PARTIALLY CONFIRMED

**Evidence:**
- `chunk_1` (section=`abstract`, page=1, 2256 chars, 322 words) contains the full abstract text. It is correctly labeled and clean:
  > *"The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely…"*
- **However**, `chunk_2` (section=`abstract`, page=2, **1 character: `"1"`**) is a garbage chunk. This is a page-number artifact from page 2 that lands in the abstract section because the section label carries forward across the page boundary, and the footer text "1" (the page number from page 1's footer appearing at the top of page 2 in PyMuPDF's extraction order) gets its own section entry.
- The abstract chunk is **separate** from front matter, which is correct.

**Problem**: The abstract at 322 words is a single chunk just under the 500-word limit. It is NOT split, which is good. But it ranks very poorly for the "main contribution" query (rank 14–16 across experiments) despite containing the gold answer. This is a **semantic mismatch** problem — the abstract's dense embedding doesn't rank well for broad conceptual queries because the embedding captures the full abstract's mixed content rather than focusing on the "contribution" sentence.

### H2: Section labeling is wrong — ✅ CONFIRMED

**Evidence from section-by-section trace:**

| Section Label | Chunks | Pages |
|---|---|---|
| front_matter | 1 | 1 |
| abstract | 2 | 1–2 |
| introduction | 1 | 2 |
| background | 1 | 2 |
| model_architecture | 6 | 2–6 |
| why_self_attention | 4 | 6–8 |
| results | 3 | 8–10 |
| conclusion | 1 | 10 |
| acknowledgements | 1 | 10 |
| **references** | **6** | **10–15** |

The `references` label covers pages 10–15, but the actual references only span pages 10–12. **Pages 13–15 are appendix "Attention Visualizations" pages** containing example sentences with `<EOS>` and `<pad>` tokens and figure captions. These are mislabeled as "references".

**Root cause** ([section_parser.py L8–L27](file:///W:/Synapse/app/ingestion/section_parser.py#L8-L27)): `KNOWN_HEADINGS` does not include `"attention visualizations"` or any appendix-related heading. The heading "Attention Visualizations" on page 13 is not in the lookup table and doesn't match the numbered-heading regex (it has no leading number), so `detect_section()` returns `None`, and the `current_section` label (`"references"`) carries forward through all appendix pages.

**Chunks labeled "references":**

| Chunk ID | Page | Chars | Alpha | Content |
|---|---|---|---|---|
| chunk_20 | 10 | 573 | 0.684 | `[1] Jimmy Lei Ba, ...` (actual references) |
| chunk_21 | 11 | 3215 | 0.723 | `[5] Kyunghyun Cho, ...` (actual references) |
| chunk_22 | 12 | 3213 | 0.721 | `[25] Mitchell P Marcus, ...` (actual references) |
| chunk_23 | 13 | 793 | 0.767 | `Attention Visualizations It is in this spirit...` **← appendix** |
| chunk_24 | 14 | 777 | 0.736 | `The Law will never be perfect... <EOS> <pad>` **← appendix** |
| chunk_25 | 15 | 780 | 0.749 | `The Law will never be perfect... <EOS> <pad>` **← appendix** |

### H3: Noisy/garbage chunks pollute the index — ✅ CONFIRMED

**Noisy chunks identified (5 total out of 26 = 19.2%):**

| ID | Reason | Section | Page | Detail |
|---|---|---|---|---|
| chunk_2 | 1 char, alpha=0.000 | abstract | 2 | Text: `"1"` (page number artifact) |
| chunk_14 | alpha=0.583 | why_self_attention | 8 | Table 2 text with many numbers |
| chunk_23 | Contains `<EOS>`, `<pad>` | references | 13 | Appendix attention visualization |
| chunk_24 | Contains `<EOS>`, `<pad>` | references | 14 | Appendix attention visualization |
| chunk_25 | Contains `<EOS>`, `<pad>` | references | 15 | Appendix attention visualization |

**Impact on retrieval:** For the query *"What is the main contribution of the paper?"*, the baseline dense top-10 includes:
- Rank 2: chunk_24 (references/appendix, page 14 — `<EOS>/<pad>` noise)
- Rank 5: chunk_23 (references/appendix, page 13 — `<EOS>/<pad>` noise)
- Rank 6: chunk_25 (references/appendix, page 15 — `<EOS>/<pad>` noise)

Three of the top-10 slots for the most important query are occupied by garbage appendix text.

### H4: Chunking is poor — ⚠️ PARTIALLY CONFIRMED

**Chunk size distribution (words):**
```
Min:      1
Max:    500
Mean:   240
Median: 224
Stdev:  154

  0- 50:   2 (includes the 1-word garbage chunk)
 50-100:   5
100-200:   4
200-300:   6
300-400:   4
400-500:   3
500-600:   2
```

**Issues found:**
1. **Section headings are stripped from chunk text** ([section_parser.py L106](file:///W:/Synapse/app/ingestion/section_parser.py#L106)): `if not detected: sections[-1]["content"] += text + " "`. This means chunks have no context about which section they belong to — the section name is only in metadata, not in the text the embedder sees.
2. **Paper title appears only in `chunk_0` (front_matter)**, which causes front_matter to rank #1 for any broad query mentioning the paper title.
3. **Overlap IS used** (75 words), which is good.
4. **Chunk sizes vary wildly** (1 to 500 words) because the chunker operates per section-entry (one entry = one section × one page), and many section entries are shorter than 500 words.

### H5: Chroma collection configuration is wrong — ❌ REFUTED

**Evidence:**
- `hnsw:space` is not explicitly set → defaults to `"l2"` (squared L2).
- Embeddings are **normalized** (all norms = 1.000000) in both `embed_documents()` and `embed_query()` → squared-L2 and cosine give identical rankings.
- **Brute-force numpy verification**: Chroma's top-10 ranking exactly matches brute-force L2 and brute-force cosine rankings for all tested queries.
- Chroma distance for first result = `0.80101573`, computed squared-L2 = `0.80101579` (floating point match) → **confirmed Chroma uses squared L2**.
- **Stored embeddings exactly match fresh re-embeddings** (max diff = `0.00000000`) → no stale embedding data.
- No duplicate entries: 26 stored = 26 regenerated, all IDs match.

> [!NOTE]
> The BGE query prefix IS correctly applied in `embed_query()` ([embeddings.py L21–L24](file:///W:/Synapse/app/retrieval/embeddings.py#L21-L24)). With vs. without prefix: same top-10 set, slightly different ordering, nearly identical MRR (0.857 vs 0.856).

### H6: Dense-only retrieval is the limit — ⚠️ PARTIALLY CONFIRMED

The baseline dense retriever achieves R@1=0.800, R@5=0.900, MRR=0.857 across 10 gold queries — but **the hardest query ("main contribution") has gold rank 14**, revealing a fundamental weakness: dense retrieval with bge-small-en-v1.5 struggles with high-level conceptual queries where the answer is in the abstract (a long, topically diverse chunk) while shorter, topic-focused chunks (front matter, appendix noise) are lexically/semantically closer to the query embedding.

Excluding noisy and front-matter/references chunks improves the "main contribution" gold rank from 14 → 8, but it still doesn't reach the top-5. This suggests the problem is partly inherent to dense-only retrieval on these chunk sizes.

---

## 4. Results Tables (Tasks 8 & 9)

### Per-Query Gold Ranks (Baseline A — Dense with BGE prefix)

| # | Query | Gold Rank | In Top-5? |
|---|---|---|---|
| 1 | What is the main contribution of the paper? | **14** | ❌ |
| 2 | What is multi-head attention? | 2 | ✅ |
| 3 | How many layers does the encoder have? | 1 | ✅ |
| 4 | What optimizer was used for training? | 1 | ✅ |
| 5 | What BLEU score (big model, EN→DE)? | 1 | ✅ |
| 6 | Why are dot products scaled? | 1 | ✅ |
| 7 | Purpose of positional encoding? | 1 | ✅ |
| 8 | Decoder preventing future attention? | 1 | ✅ |
| 9 | Training data for EN→DE? | 1 | ✅ |
| 10 | Dimensionality of the model? | 1 | ✅ |

### Experiment Summary

| Experiment | R@1 | R@5 | R@10 | MRR | Δ MRR vs A |
|---|---|---|---|---|---|
| **A. Dense + BGE prefix** (baseline) | 0.800 | 0.900 | 0.900 | 0.857 | — |
| **B. Dense, no prefix** | 0.800 | 0.900 | 0.900 | 0.856 | −0.001 |
| **C. Exclude noisy chunks** | 0.800 | 0.900 | 1.000 | 0.860 | +0.003 |
| **D. Exclude front_matter + references** | 0.800 | 0.900 | 1.000 | 0.863 | +0.006 |
| **E. BM25 only** | 0.500 | 0.800 | 1.000 | 0.621 | −0.236 |
| **F. Hybrid RRF (Dense+BM25)** | 0.700 | 0.900 | 0.900 | 0.767 | −0.090 |
| **G. Cross-encoder rerank (top-20)** | 0.400 | 1.000 | 1.000 | 0.653 | −0.204 |

> [!WARNING]
> **Cross-encoder reranking (Experiment G)** surprisingly performed **worse** than the dense baseline (MRR 0.653 vs 0.857, R@1 0.400 vs 0.800). While it achieved perfect R@5 and R@10, it demoted several queries. The reranker struggles because (1) it only reranks the dense top-20, so if the gold chunk is at dense rank 14 it may appear, but the reranker may still rank noise higher, and (2) the `bge-reranker-base` model, being small (278M params), assigns very low scores to most passages (many scores < 0.01), making ranking unstable. For "main contribution" it improved from rank 14 → rank 2, but for 6 other queries it worsened rankings (e.g., "optimizer" from 1→1 false match on references, "dimensionality" from 1→5). A larger reranker or a filtered candidate pool would help.

### Key observations per experiment

- **B (no prefix)**: The BGE query instruction prefix makes almost no difference. Same top-10 set, nearly identical MRR. The "main contribution" query actually ranks worse (14→16).
- **C (exclude noisy)**: Removing 5 noisy chunks improves R@10 from 0.900→1.000 and moves the "main contribution" gold rank from 14→10. The 3 `<EOS>/<pad>` chunks were occupying top-10 slots.
- **D (exclude front_matter + references)**: Removes 7 chunks (front_matter + all references). "Main contribution" gold rank improves to 8. The front_matter chunk (title/authors) was always rank-1 for broad queries.
- **E (BM25 only)**: Much worse overall (MRR 0.621). BM25 struggles with semantic queries but gets "main contribution" to rank 8 (better than dense's 14).
- **F (Hybrid RRF)**: Worse than dense alone (MRR 0.767). The BM25 signal hurts queries where dense was already rank-1. "Main contribution" at rank 11.
- **G (Cross-encoder rerank)**: R@5=1.000 and R@10=1.000, but R@1=0.400 and MRR=0.653 — worse than baseline. The small reranker (`bge-reranker-base`, 278M params) produces very low, unstable scores (most < 0.01) and cannot reliably rank the correct chunk first. It did improve "main contribution" from rank 14→2, but degraded 6 other queries. The key win: **all gold chunks are within the dense top-20 recall pool**, so the approach is sound — a larger reranker would help.

---

## 5. Root Causes — Ranked by Measured Impact

### Root Cause #1: Appendix pages mislabeled as "references" (H2 + H3)

**Impact**: 3 of the top-10 results for the most important query are garbage `<EOS>/<pad>` appendix chunks. Excluding them improves the "main contribution" query from rank 14 → rank 10.

**Location**: [section_parser.py L8–L27](file:///W:/Synapse/app/ingestion/section_parser.py#L8-L27) — `KNOWN_HEADINGS` doesn't include `"attention visualizations"` or any appendix heading.

### Root Cause #2: Front matter chunk is semantically too close to broad queries (H4)

**Impact**: `chunk_0` (title + author names + affiliations, 71 words) always ranks #1 for high-level queries like "main contribution" because it contains "Attention Is All You Need" — the paper title that is semantically very close to any query *about* the paper. This pushes the actual answer further down.

**Location**: [section_parser.py L79](file:///W:/Synapse/app/ingestion/section_parser.py#L79) — front matter has no special handling. [chunker.py](file:///W:/Synapse/app/ingestion/chunker.py) chunks it like any other section.

### Root Cause #3: Section headings stripped from chunk text (H4)

**Impact**: Only 2 of 26 chunks have their section heading in the text. The embedder never sees "Abstract:", "Model Architecture:", etc. — this context would help the embedder understand what each chunk is about and improve retrieval for section-aware queries.

**Location**: [section_parser.py L106](file:///W:/Synapse/app/ingestion/section_parser.py#L106) — heading text is excluded from body content.

### Root Cause #4: Garbage 1-character chunk (H1 + H3)

**Impact**: `chunk_2` (text: `"1"`, alpha=0.000) is a page-number artifact labeled "abstract". It wastes an index slot and confusingly shows up in results (rank 11 without prefix for "main contribution" with cosine sim 0.509 — meaninglessly high for a single digit).

**Location**: [section_parser.py L96](file:///W:/Synapse/app/ingestion/section_parser.py#L96) — the page-break logic creates a new section entry when the page changes, capturing stray footer/header text in a tiny section entry. No minimum-length filter.

### Root Cause #5: Dense-only retrieval on long chunks (H6)

**Impact**: Even after removing all noise, the "main contribution" query still ranks the abstract (322 words) at position 8–10. The abstract covers many topics; its embedding is an average that doesn't match well against specific conceptual queries. Cross-encoder reranking or chunk subdivision could help.

---

## 6. Prioritized Fix List

| Priority | Fix | File(s) | Expected Benefit |
|---|---|---|---|
| **P0** | Add `"attention visualizations"` (and a catch-all appendix pattern) to `KNOWN_HEADINGS`, or add a separate `appendix` label. | `app/ingestion/section_parser.py` L8–L27 | Stops appendix pages from being labeled "references". Eliminates 3 noisy chunks from results. |
| **P0** | Add a minimum-chunk-length filter (e.g., skip chunks < 20 chars) in `PaperChunker.create_chunks()` or in `PaperVectorStore.add_chunks()`. | `app/ingestion/chunker.py` L42–L64 or `app/retrieval/vector_store.py` L26 | Eliminates the 1-char garbage chunk and any similar artifacts. |
| **P1** | Filter out chunks with `<EOS>`, `<pad>`, or alpha ratio < 0.5 before indexing. | `app/retrieval/vector_store.py` L21 (pre-filter) | Removes all appendix garbage from the index even without fixing section labeling. |
| **P1** | Prepend the section heading to each chunk's text before embedding, e.g., `f"{section_name}: {chunk_text}"`. | `app/ingestion/chunker.py` L44 | Gives the embedder section context, improving ranking for section-aware queries. |
| **P1** | Exclude or down-weight front_matter chunks from retrieval results (or don't index them). | `app/retrieval/vector_store.py` L55 (post-filter) or `app/ingestion/chunker.py` L36 (skip) | Prevents title/author block from dominating results for broad queries. |
| **P2** | Set `hnsw:space` explicitly to `"cosine"` in `get_or_create_collection()`. | `app/retrieval/vector_store.py` L15–L17 | No ranking change (embeddings are normalized), but makes intent explicit and prevents bugs if normalization is ever removed. |
| **P2** | Reduce `CHUNK_SIZE` from 500 to ~200 words to create more focused chunks. | `app/config.py` L23 | Smaller chunks produce embeddings closer to specific topics, improving precision. |
| **P3** | Add cross-encoder reranking of the top-K results (e.g., `BAAI/bge-reranker-base`). | `app/retrieval/reranker.py` (currently empty) | Joint query–document scoring should dramatically improve ranking for hard queries. |
| **P3** | Implement hybrid retrieval (BM25 + dense with RRF) in `app/retrieval/hybrid.py` (currently empty). | `app/retrieval/hybrid.py` | Provides keyword-matching signal that complements dense retrieval, though our experiments show mixed results without further tuning. |

---

## 7. Surprising Findings

1. **The BGE query instruction makes almost no difference** (MRR 0.857 → 0.856 without it). Despite BGE documentation recommending it, the small model seems to produce nearly equivalent rankings either way. The top-10 sets are identical; only minor rank swaps occur.

2. **Hybrid RRF (Dense + BM25) is WORSE than dense alone** (MRR 0.767 vs 0.857). BM25 hurts queries where dense already ranks well (8 out of 10 queries have rank-1 in dense) by pulling in BM25's lower-quality rankings. RRF would need careful tuning (e.g., different k values, or only applying BM25 when dense confidence is low).

3. **The `why_self_attention` section in the code captures training details**. The section_parser detects "4 Why Self-Attention" as a heading on page 6, but training setup (Section 5) on pages 7–8 also falls under `why_self_attention` because "5 Training" and its subsections ("5.1 Training Data and Batching", "5.2 Hardware and Schedule", "5.3 Optimizer") are either not detected as headings (possibly due to font size/bold detection) or the top-level heading "Training" is not in `KNOWN_HEADINGS`. This means 4 chunks spanning pages 6–8 are mislabeled as `why_self_attention` when they actually contain training details and experimental setup (Table 2).

4. **Page-level section splitting creates many small chunks**. The section_parser creates a new section entry at every page boundary ([section_parser.py L96](file:///W:/Synapse/app/ingestion/section_parser.py#L96): `sections[-1]["page"] != page["page"]`). Combined with the 500-word chunk size, this means most section entries are under 500 words and produce exactly one chunk. Only 4 of 24 section entries exceed 500 words and get split. This fragmenting hurts retrieval because related content that spans a page boundary ends up in separate, unlinked chunks.

5. **`chunk_14` (Table 2 contents) has alpha ratio 0.583** because it's mostly numeric table data. It's not "noisy" per se — it contains real BLEU scores — but it shows that table-heavy chunks embed poorly for natural-language queries.

---

## 8. Debug Artifacts

All investigation scripts and outputs are in [`debug/`](file:///W:/Synapse/debug/):

| File | Purpose |
|---|---|
| [`chunks_dump.csv`](file:///W:/Synapse/debug/chunks_dump.csv) | Full index dump (26 rows) |
| [`sections_dump.json`](file:///W:/Synapse/debug/sections_dump.json) | Raw section entries from section_parser |
| [`stored_chunks.json`](file:///W:/Synapse/debug/stored_chunks.json) | Full stored chunks with embeddings |
| [`regen_chunks.json`](file:///W:/Synapse/debug/regen_chunks.json) | Regenerated chunks from PDF |
| [`noisy_ids.json`](file:///W:/Synapse/debug/noisy_ids.json) | IDs of 5 noisy chunks |
| [`gold_queries.json`](file:///W:/Synapse/debug/gold_queries.json) | 10 gold queries with expected substrings |
| [`experiment_results.json`](file:///W:/Synapse/debug/experiment_results.json) | Metrics for all experiments |
| [`task1_dump_index.py`](file:///W:/Synapse/debug/task1_dump_index.py) | Dump + compare stored vs regenerated |
| [`task3456_hypotheses.py`](file:///W:/Synapse/debug/task3456_hypotheses.py) | Hypothesis testing H1–H4 |
| [`task7_chroma_verify.py`](file:///W:/Synapse/debug/task7_chroma_verify.py) | Chroma vs brute-force verification |
| [`task89_evaluation.py`](file:///W:/Synapse/debug/task89_evaluation.py) | Gold-query evaluation + experiments A–F |
| [`task9e_crossencoder.py`](file:///W:/Synapse/debug/task9e_crossencoder.py) | Cross-encoder reranking experiment (Experiment G) |
