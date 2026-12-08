# BGE Token Truncation Impact Audit (`token_truncation_audit_report.md`)

**Script:** `debug/paper_preflight/run_truncation_audit.py`  
**Data:** `debug/paper_preflight/token_truncation_audit.json`  
**Papers Audited:** `2305.13062v5`, `2402.02998v2`, `2402.01149v1`, `2212.10535v2`, `2111.08647v2` (`170` total chunks)

---

## 1. Phase 1 — Verified Embedding Configuration

- **Model:** `BAAI/bge-small-en-v1.5` (`app/config.py:17`, `app/retrieval/embeddings.py:9-18`).
- **Verified `max_seq_length`:** `512` (`st_model.max_seq_length = 512`, `tokenizer.model_max_length = 512`, and `st_model.tokenize(["token " * 600])["input_ids"].shape[1] == 512`).
- **Automatic truncation:** Yes — `SentenceTransformer` silently truncates inputs exceeding `512` tokens (`510` content tokens + `[CLS]` + `[SEP]`).
- **Section prefix & preprocessing:** `PaperVectorStore.add_chunks()` (`app/retrieval/vector_store.py:26-30`) passes `chunk["text"]` (`"Section: {section_name}\n\n{chunk}"`) directly to `EmbeddingService.embed_documents()` with **no additional preprocessing**. Thus, `"Section: {section_name}\n\n"` counts toward the `512`-token budget.

---

## 2. Phase 2–4 — Per-Paper Truncation & Overlap Recovery

| Paper | Total Chunks | `>512` Toks | Total Toks | Visible Toks | Excluded Toks | Avg Excl (Affected) | Max Excl | Recovery (`A` / `B` / `C`) | Affected Sections |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2305.13062v5` | `32` | `20` (`62.5%`) | `21,169` | `13,303` | `7,866` | `393.30` | `1,322` | `0 / 13 / 7` | `abstract` (1), `introduction` (10), `experiments` (1), `results` (1), `methods` (1), `references` (4), `appendix` (2) |
| `2402.02998v2` | `35` | `19` (`54.3%`) | `17,447` | `13,705` | `3,742` | `196.95` | `701` | `0 / 8 / 11` | `introduction` (2), `the_bloop_algorithm` (4), `theoretical_analysis` (2), `methods` (1), `experiments` (3), `references` (2), `appendix` (5) |
| `2402.01149v1` | `26` | `13` (`50.0%`) | `12,478` | `9,216` | `3,262` | `250.92` | `719` | `0 / 7 / 6` | `introduction` (1), `background` (3), `scale_disequilibrium` (5), `results` (1), `references` (3) |
| `2212.10535v2` | `51` | `34` (`66.7%`) | `33,256` | `23,873` | `9,383` | `275.97` | `510` | `0 / 21 / 13` | `introduction` (1), `methods` (10), `references` (23) |
| `2111.08647v2` | `26` | `7` (`26.9%`) | `8,735` | `7,775` | `960` | `137.14` | `268` | `0 / 3 / 4` | `related_work` (3), `experiments` (2), `references` (2) |
| **Aggregate** | **`170`** | **`93` (`54.7%`)** | **`93,085`** | **`67,872`** | **`25,213`** | **`271.11`** | **`1,322`** | **`0 / 52 / 41`** | — |

### Why Overlap Fails to Recover Truncated Content (`A_complete = 0`, `C_unrecovered = 41`)
1. **No cross-page or cross-section overlap:** `SectionParser.organize()` creates a separate entry per `(section, page)`, and `PaperChunker.create_chunks()` chunks each entry independently. Therefore, the final chunk of every `(section, page)` block has **no overlapping neighbor** (`41/93` truncated chunks are `C_unrecovered`).
2. **Tail exceeds `75`-word overlap:** When a chunk loses `137`–`1,322` tokens (`~100`–`900` words), `CHUNK_OVERLAP = 75` words only repeats the *last* 75 words of the chunk into the next chunk—leaving the earlier portion of the truncated tail unrepresented in both chunks (`52/93` `B_partial`, `0/93` `A_complete`).
3. **High-value content in truncated tails:** Across the `93` truncated chunks, truncated tails include `8` caption blocks (`5` in `2305.13062`), `30` equation-rich tails (`11` in `2402.02998`, `9` in `2212.10535`, `8` in `2402.01149`), `7` appendix tails (`5` in `2402.02998`, `2` in `2305.13062`), and `34` reference tails (`23` in `2212.10535`).

---

## 3. Phase 5 — Aggregate Representation & Shortlist Suitability

- **Full extracted text (canonical body):** `320,698` chars
- **Full chunk text stored in ChromaDB (with `Section:` prefixes + overlaps):** `350,101` chars (`93,085` tokens)
- **Text visible to `BAAI/bge-small-en-v1.5`:** `261,660` chars (**`74.74%`** of stored chunk chars; `67,872 / 93,085 =` **`72.91%`** of chunk tokens).

### Recommendation
**Keep the 5-paper shortlist (`170` chunks) under the frozen Gate 1 / Gate 2 protocol**, without modifying `CHUNK_SIZE` or `CHUNK_OVERLAP`:
1. Truncation is a **real system behavior of the frozen `500`-word chunker** that Gate 1 is explicitly designed to test (`Dense @ k` vs. `BM25` vs. `Hybrid RRF @ k`, where BM25 indexes 100% of the stored chunk text even when BGE truncates after 512 tokens).
2. If Gate 1 fails (`Hybrid RRF @ 8 < 0.90` all-gold chunk recall), `05_frozen_preregistration.md` / `04_recommendation_and_experiment.md` already specifies `250`-token paragraph-aware re-chunking as the exact next diagnostic step.
3. Because gold annotations in `benchmark/` are indexed against the **complete extracted text** (independent of `PaperChunker` truncation), the benchmark remains valid both before and after any future chunker upgrade.
