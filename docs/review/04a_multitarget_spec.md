# Phase 4 Deterministic Multi-Target Routing Spec (`[DEV-ONLY]`)

**Status:** Written **before** execution. All results from this module are labeled **`[DEV-ONLY]`** because the rules were directly informed by the `qa_06` (multi-clause starvation) and `qa_10` (multi-figure `Figures 3, 4, and 5`) failures.

## Deterministic Sub-Query Decomposition Rules

1. **Plural/List Figure, Table, and Section Extraction:**
   - Match patterns such as `Figures 3, 4, and 5`, `Figure 3`, `Tables 1 and 2`, `Sections 3.1 and 3.2`.
   - Regex:
     - List form: `\b(Figures|Figs\.|Tables|Sections)\s+(\d+(?:\.\d+)*(?:\s*,\s*\d+(?:\.\d+)*)*(?:\s*,?\s*and\s+\d+(?:\.\d+)*)?)\b`
     - Singular form: `\b(Figure|Fig\.|Table|Section)\s+(\d+(?:\.\d+)*)\b`
   - When `>= 2` distinct references of the same type are found (e.g., `Figure 3`, `Figure 4`, `Figure 5`), emit one sub-query per reference by pairing the normalized reference (`"Figure 3"`) with the remaining question text.

2. **Coordinated Noun-Phrase / Multi-Clause Splitting (when Rule 1 yields `< 2` targets):**
   - Look for comma/conjunction-separated lists of `>= 2` content items before a verb phrase (e.g. `"What datasets, optimizer, and learning rate schedule were used..."`) or independent `wh-` clauses joined by `, and` / `and`.
   - Each extracted clause/item is paired with the shared question predicate to form a sub-query.

3. **Fallback:**
   - If neither Rule 1 nor Rule 2 produces `>= 2` sub-queries, fall back to a single target (the original question).

## Per-Target Round-Robin Quota

- Given `m` sub-queries (`q_1, ..., q_m`), score all candidate units against each `q_i` independently using the base ranker (Cross-Encoder or `RRF_prefix`).
- Merge via **round-robin selection** across the `m` ranked lists (skipping already-selected `global_uid`s) until the matched budget `K` is reached. This guarantees each target receives `floor(K / m)` to `ceil(K / m)` slots before any single target can monopolize the budget.
