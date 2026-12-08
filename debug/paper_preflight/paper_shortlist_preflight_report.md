# Synapse Benchmark Paper Shortlist Preflight Report (Item 10a)

**PyMuPDF Version:** `2.1` | **Production Chunking Config:** `CHUNK_SIZE = 500` words, `CHUNK_OVERLAP = 75` words, `BAAI/bge-small-en-v1.5` (`max_seq_length = 512` tokens)  
**Machine-Readable Results:** `debug/paper_preflight/paper_shortlist_preflight.json`  
**Downloaded PDFs:** `debug/paper_preflight/pdfs/`

---

## 1. Summary & Candidate Classification

| arXiv ID | Version | Duplicate Status | Pages | Words | Sections | Chunks | Structure | Extraction Status | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `2305.13062` | `v5` | Clean (`0` hits) | `11` | `10,094` | `10` | `32` | Table-heavy empirical benchmark (`9` tbls, `3` figs, appendix) | Clean text; running headers (`5x`), `20/32 >512` BGE toks | **PASS WITH KNOWN LIMITATIONS** |
| `2402.02998` | `v2` | Clean (`0` hits) | `16` | `10,007` | `12` | `35` | Equation/proof-heavy (`242` eq markers, `6`-chunk appendix) | Clean text; title header (`16x`), `19/35 >512` BGE toks | **PASS WITH KNOWN LIMITATIONS** |
| `2402.01149` | `v1` | Clean (`0` hits) | `10` | `6,781` | `10` | `26` | Architecture/feature fusion (`110` eqs, `(a)-(d)` multi-panel) | Clean text; title header (`10x`), `13/26 >512` BGE toks | **PASS WITH KNOWN LIMITATIONS** |
| `2312.08782` | `v3` | Clean (`0` hits) | `42` | `26,613` | `5` | `81` | Long robotics survey (`8` figs, `7` tbls) | `43/81` chunks collapsed into `introduction`, `31/81` refs, `49/81 >512` toks | **FAIL** (severe section collapse & bloat) |
| `2212.10535` | `v2` | Clean (`0` hits) | `25` | `17,171` | `6` | `51` | Math reasoning survey (`8` tbls, `3` figs, `136` eqs) | `30/51` (`58.8%`) refs, `461` broken hyphens, `34/51 >512` toks | **PASS WITH KNOWN LIMITATIONS** |
| `2111.08647` | `v2` | Clean (`0` hits) | `10` | `5,410` | `12` | `26` | Data-centric NLP benchmark (`9` tbls, `5` figs) | `3` false list-item section names, `7/26 >512` toks | **PASS WITH KNOWN LIMITATIONS** |

---

## 2. Phase 1 & 3 — Canonical arXiv Metadata & PDF Preservation

1. **`2305.13062v5` (2023):** *Table Meets LLM: Can Large Language Models Understand Structured Table Data? A Benchmark and Empirical Study* — Yuan Sui, Mengyu Zhou, Mingjie Zhou, Shi Han, Dongmei Zhang (`5` authors). URL: `https://arxiv.org/pdf/2305.13062v5.pdf` | Size: `862,977` bytes | SHA-256 prefix: `04be5b0cc1ed1d52...` (full digest in JSON).
2. **`2402.02998v2` (2024):** *Careful with that Scalpel: Improving Gradient Surgery with an EMA* — Yu-Guan Hsieh, James Thornton, Eugene Ndiaye, Michal Klein, Marco Cuturi, Pierre Ablin (`6` authors). URL: `https://arxiv.org/pdf/2402.02998v2.pdf` | Size: `2,124,570` bytes | SHA-256 prefix: `69235d3f632aa8b1...`.
3. **`2402.01149v1` (2024):** *Scale Equalization for Multi-Level Feature Fusion* — Bum Jun Kim, Sang Woo Kim (`2` authors). URL: `https://arxiv.org/pdf/2402.01149v1.pdf` | Size: `825,778` bytes | SHA-256 prefix: `5e32e52dde689f91...`.
4. **`2312.08782v3` (2023):** *Toward General-Purpose Robots via Foundation Models: A Survey and Meta-Analysis* — Yafei Hu, Quanting Xie, Vidhi Jain, et al. (`23` authors). URL: `https://arxiv.org/pdf/2312.08782v3.pdf` | Size: `9,191,624` bytes | SHA-256 prefix: `ded6113098331365...`.
5. **`2212.10535v2` (2022):** *A Survey of Deep Learning for Mathematical Reasoning* — Pan Lu, Liang Qiu, Wenhao Yu, Sean Welleck, Kai-Wei Chang (`5` authors). URL: `https://arxiv.org/pdf/2212.10535v2.pdf` | Size: `792,857` bytes | SHA-256 prefix: `02d0c3642f6b4a58...`.
6. **`2111.08647v2` (2021):** *DataCLUE: A Benchmark Suite for Data-centric NLP* — Liang Xu, Jiacheng Liu, Xiang Pan, Xiaojing Lu, Xiaofeng Hou (`5` authors). URL: `https://arxiv.org/pdf/2111.08647v2.pdf` | Size: `637,500` bytes | SHA-256 prefix: `875b5fb7d1b13fd5...`.

---

## 3. Phase 2 — Duplicate & Prior-Use Audit

- `data/papers/`: contains only `1706.03762.pdf` (`data/parsed/` empty).
- `benchmark/papers/`: empty (`0` files).
- `debug/`: `0` occurrences of any candidate arXiv ID across all `.json`, `.csv`, `.md`, and `.py` files.
- `data/chroma_db` (read-only): `research_papers` collection contains `26` chunks for `paper_id = ['1706.03762']` only.
- **Result:** All `6` candidates are completely unused and non-duplicate.

---

## 4. Phase 4 & 5 — Extraction, Structural Parsing, Chunking & Visual Inspection

- **Zero empty pages or `\ufffd` replacement characters** across all `6` papers (`nonempty_pages == total_pages`, `replacement_char_count == 0`, `dropped_short_chunks == 0`).
- **Concrete layout/extraction findings:**
  1. **Running headers (`2305.13062`, `2402.02998`, `2402.01149`):** `PDFParser` preserves running headers verbatim (e.g., `"WSDM ’24, March 4–8, 2024, Mérida, Yucatán, Mexico."` `5x` in `2305.13062`; paper title `16x` in `2402.02998` and `10x` in `2402.01149`), contaminating chunk prose.
  2. **Table reading order (`2305.13062`, `2111.08647`, `2212.10535`):** `PDFParser` linearizes table cells in row-major order without column delimiters (e.g. `2111.08647` p.3 `Corpus Train Dev Test... CIC 10000 2000...`, plus `fi` ligatures like `Classiﬁcation`).
  3. **Section parsing collapse (`2312.08782`, `2212.10535`, `2111.08647`):**
     - `2312.08782` (single-column, 42p) fails `SectionParser` heading detection on unnumbered/styled survey headings, dumping **`43/81` chunks into `introduction`** and **`31/81` into `references`**, with `has_conclusion=False`.
     - `2212.10535` parses only `6` sections, with **`30/51` (`58.8%`) chunks in `references`** and `461` hyphenation line-breaks (`broken_hyphen_count`).
     - `2111.08647` misclassifies `3` bold numbered list items as section names (`training_dynamic_we_record_the_prediction`, `bootstrapping_label_correction_bootstrap`, `label_correction_evaluation_we_get_75_35`).
  4. **Caption & BGE truncation:** `2402.02998` and `2402.01149` have `0` `Figure N:`/`Table N:` colon-style captions (they use period/IEEE caption conventions). Across all `6` papers, `142/251` (`56.6%`) chunks exceed `512` BGE tokens (`max_words_per_chunk = 502`, up to `1,834` BGE tokens in `2305.13062` due to dense tables/references).

---

## 5. Phase 6 & 7 — Structural Diversity, Aggregate Size & Final Recommendation

- **All 6 papers combined:** `251` chunks (exceeds `150`–`200` target).
- **Comparing `2305.13062` vs. `2111.08647`:** Both are `10`–`11`-page two-column empirical benchmark papers (`9` tables each). `2305.13062` (`32` chunks) is cleaner structurally (`10` accurate sections + `3`-chunk appendix, vs. `2111.08647`'s `3` false list-item sections and no appendix), though keeping `2111.08647` (`26` chunks) as a 5th paper is useful to hit `170` chunks while excluding the broken `81`-chunk `2312.08782`.
- **Recommended 5-Paper Set (`170` chunks total — within `150`–`200` target):**
  1. `2305.13062v5` (`32` chunks) — Table-heavy empirical benchmark + appendix.
  2. `2402.02998v2` (`35` chunks) — Equation/derivation-heavy paper + proof appendix.
  3. `2402.01149v1` (`26` chunks) — Computer-vision architecture / multi-level feature fusion + multi-panel figures.
  4. `2212.10535v2` (`51` chunks, `21` non-reference body chunks) — Mathematical reasoning survey with taxonomy/tables.
  5. `2111.08647v2` (`26` chunks) — Data-centric NLP benchmark with dataset/metric tables.
  - **Aggregate:** `32 + 35 + 26 + 51 + 26 = 170` chunks (`140`–`170` range; `0` overlap with `1706.03762`).
- **Excluded Candidate:** `2312.08782v3` (**FAIL**, `81` chunks) — `43` chunks collapsed into `introduction` and `31` in `references` due to `SectionParser` failure, plus excessive size (`81` chunks alone would push any 5-paper set to `200`–`251` chunks).
