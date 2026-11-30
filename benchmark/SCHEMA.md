# Benchmark Annotation Schema (`benchmark/SCHEMA.md`)

One JSON file per held-out paper (e.g. `benchmark/papers/<arxiv_id>.json`).  
**Rule:** All annotations must be authored from `extracted_text_path` **before** running or viewing any retriever or model output.

## Top-Level Paper Object

| Field | Type | Description |
| :--- | :--- | :--- |
| `paper_id` | `str` | Canonical paper identifier (e.g., `"2005.11401"`). Must NOT be `"1706.03762"`. |
| `arxiv_id` | `str` | arXiv identifier (e.g., `"2005.11401"`). |
| `extracted_text_path` | `str` | Workspace-relative path to the exact UTF-8 LF text extracted via `PDFParser` → `SectionParser` → `PaperChunker.clean_extraction_noise` (e.g., `"benchmark/extracted/2005.11401.txt"`). |
| `extracted_text_sha256` | `str` | 64-char lowercase SHA-256 hex digest of the canonical LF-normalized UTF-8 extracted text (required in full mode; warning if missing in `--pilot`). |
| `questions` | `list[Question]` | List of annotated questions for this paper. |

## `Question` Object

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `str` | Unique question ID across the benchmark (e.g., `"2005.11401_q01"`). |
| `question` | `str` | Question text. |
| `type` | `str` | One of: `"definition"`, `"numeric_fact"`, `"figure_specific"`, `"table_specific"`, `"equation"`, `"multi_target"`, `"comparison"`, `"unanswerable"`. |
| `gold_direct` | `list[QuoteSpan]` | Minimal exact substring(s) that directly state the answer. Must be `[]` if `answerable=false`. |
| `gold_supporting` | `list[QuoteSpan]` | Adjacent definitions, conditions, or context needed to interpret `gold_direct` without ambiguity. Must be `[]` if `answerable=false`. |
| `expected_answer` | `str` | Short, free-text reference answer (or explicit abstention note if `answerable=false`). |
| `answerable` | `bool` | `true` if answerable from the paper; `false` iff `type == "unanswerable"`. |
| `annotated_at` | `str` | ISO-8601 timestamp with timezone (e.g., `"2026-11-30T14:00:00+05:30"`). |
| `annotator_notes` | `str` | Optional short rationale or ambiguity note. |

## `QuoteSpan` Object

| Field | Type | Description |
| :--- | :--- | :--- |
| `quote` | `str` | Exact substring of `extracted_text_path`. |
| `start` | `int` | 0-based inclusive start character offset in `extracted_text_path`. |
| `end` | `int` | 0-based exclusive end character offset (`text[start:end] == quote`). |

## Extracted Text Canonicalization & SHA-256 Integrity
- `extracted_text_sha256` is the SHA-256 hex digest (`^[0-9a-f]{64}$`) of the canonical extracted text encoded as UTF-8.
- **Canonicalization:** `CRLF` (`\r\n`) and lone `CR` (`\r`) are normalized to `LF` (`\n`) with **no other text transformations** (all spaces, punctuation, section/page headers, and separators are preserved verbatim).
- Gold `start`/`end` character offsets index this canonical LF-normalized text, so newline-only representation changes (`LF` vs. `CRLF` on Windows) do not change `extracted_text_sha256` or character offsets.
- **Structural boundaries:** Generated `Section: {section} | Page: {page}\n` headers and `\n\n` inter-block separators are structural framing, not valid gold evidence. Gold spans in `gold_direct` and `gold_supporting` must be non-empty, must not overlap generated headers or inter-block separators, and must not cross an extraction block boundary. Ordinary paragraph `\n\n` breaks *within* the same block are allowed.
- **Span disjointness (`gold_direct` & `gold_supporting`):** All valid spans across `gold_direct + gold_supporting` must be pairwise character-disjoint (`max(a, c) >= min(b, d)` under half-open `[start, end)` semantics). Cross-category and intra-category duplicates, partial overlaps, and containments are rejected; adjacent spans (`end_1 == start_2`) and continuous multi-sentence quotations within a single span are allowed. To avoid `direct`/`supporting` label collisions during sentence-unit evaluation, sentence-boundary-aligned annotations are recommended.
- **Chunk coordinates:** `PaperChunker` splits/rejoins whitespace and uses word overlap without storing global offsets; therefore chunk-relative offsets are separate coordinates, and a single global gold span may map to multiple overlapping chunks (all matching chunks must be tracked explicitly rather than picking only the first).
- **Validation behavior:** A missing `extracted_text_sha256` emits a warning in `--pilot` mode and an error in full mode; an invalid hex format or hash mismatch is an error in **both** modes.

## Corpus Minimums (`docs/review/05_frozen_preregistration.md`)

### Full Benchmark (Default)
- `>= 5` held-out papers (`0` overlap with `1706.03762`)
- `>= 40` total questions across all paper JSONs
- `>= 4` `unanswerable` questions (`answerable: false`)

### Pilot Mode (`--pilot`)
- `>= 2` held-out papers (`0` overlap with `1706.03762`)
- `>= 16` total questions across all paper JSONs
- `>= 4` `unanswerable` questions (`answerable: false`) — **unchanged in both modes**

Pilot mode relaxes corpus-size minimums (`papers` and `total_questions`) only; every annotation-integrity, schema, offset, forbidden-key, and timestamp check remains identical.

### CLI Examples
```powershell
# Full benchmark (default glob: benchmark/papers/*.json)
python -m benchmark.validate

# Pilot benchmark (default glob: benchmark/papers/*.json)
python -m benchmark.validate --pilot

# Pilot benchmark with explicit paper paths
python -m benchmark.validate --pilot benchmark/papers/paper_a.json benchmark/papers/paper_b.json
```

## Git-Based Timestamp Integrity Audit
`benchmark/validate.py` runs a read-only Git audit (`git status --porcelain`, `git ls-files`, and `git log --follow --format=%cI`) on each paper JSON:
- **Pilot mode (`--pilot`):** Untracked or uncommitted (staged/unstaged) files emit a non-blocking warning. If a file is tracked and clean and retrieval outputs exist, its latest Git committer timestamp (`latest_commit_cI`) must precede every retrieval-output modification time.
- **Full mode (default):** When no retrieval outputs exist yet, untracked/dirty files warn so annotation preparation is not blocked. Once retrieval-output files exist, every paper JSON must be **tracked and clean** in Git, and `latest_commit_cI` must be strictly earlier than every retrieval-output timestamp (even if `annotated_at` was backdated). Multiple commits prior to retrieval are permitted.
- **Outside Git / Git unavailable:** Emits a warning and falls back to `annotated_at` checks without crashing (in full mode with retrieval outputs, files outside the Git repository fail validation).
- **Audit scope:** Git committer timestamps provide a practical temporal audit trail, not cryptographic proof, and do not make local Git history tamper-proof.
