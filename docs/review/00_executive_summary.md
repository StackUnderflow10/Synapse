# Executive Summary: Synapse Retrieval & Evidence Selection Review

## 1. What Is Fundamentally Wrong or Insufficient?
1. **Production vs. Prototype Gap:** Production `app/` only runs dense `top_k=5` Chroma retrieval into chunk-level `[E1]..[E5]` generation (`app/generation/qa.py:33-161`); `hybrid.py`, `reranker.py`, and evaluation metrics are `0`-byte stubs (`[CODE]`).
2. **Coarse `top_k=5` Dense Retrieval:** Dense `top_k=5` drops `qa_10` Figure 4 (`chunk_24`, rank `6`), capping corpus-wide recall at `0.9111` (`0.5556` on `qa_10`), while `6/26` chunks exceed BGE's `512`-token limit (`516`–`960` tokens) (`[MEASURED]`).
3. **Multi-Stage 3B Selection Instability & Under-Powered `n=5` Dev Set:** Multi-stage/requirement-aware `qwen2.5:3b` (Conditions B/C) suffered schema drift and over/under-selection (`P=0.1934, R=0.4044` in C). Meanwhile, flat sentence rankers without cross-encoding or parent context also underperform single-stage Qwen (`0.5111`–`0.5444` vs `0.8000` recall at matched size). At `n=5`, all pairwise differences among A, B, and C have `95%` paired CIs crossing `0` (`[MEASURED]`).

## 2. What Is Already Good and Must Not Be Rewritten?
- Lossless character-offset segmentation (`segment_chunk_structured`, byte-for-byte chunk reconstruction) and inline subsection heading separation (`3.2 Attention`, `5.3 Optimizer`).
- Figure `N` metadata attribution and paragraph/subsection-bounded `expand_structured_units(..., window_size=1)`.
- Strict Pydantic citation validation (`Citation` / `QAResponse` in `app/schemas/answer.py`) and zero runtime gold leakage.

## 3. What Should We Stop Doing?
- **Stop** using `qwen2.5:3b` for multi-stage query decomposition, chunk gating, or ranking-style unit selection.
- **Stop** evaluating architecture changes on `n=5` single-paper questions with `unit_recall_within_retrieved` (which hides retrieval misses like `chunk_24`).
- **Stop** chunking at `500` words (`> 512` BGE tokens) across mid-sentence equation/table boundaries.

## 4. Most Promising Architecture
**Hybrid Chunk Retrieval (`BGE-small + BM25 → RRF k=60`, `top_k=8..10`) → Lossless Prefixed Sentence Units → Cross-Encoder Reranker (`BAAI/bge-reranker-base`, `DIRECT` evidence) → Paragraph-Aware `win-1` Expansion (`SUPPORTING` context) → `qwen2.5:3b` Cited Synthesis Only.**
- On `n=5`, chunk `Hybrid RRF` hits `1.0000` `All-Gold R@5` (`[MEASURED]`), and `CrossEncoder + win-1` hits `uR=0.7044` (`sR=0.6963`, or `uR=0.7822, sR=0.7643` with `[DEV-ONLY]` multi-target routing) with zero LLM selection calls (`[MEASURED]`).

## 5. Single Next Experiment (Offline, No Live Qwen)
Run a **two-gate held-out evaluation** on **`n = 40` questions across `5` arXiv papers** (`~150–200` chunks, `0` overlap with `1706.03762`), sized via paired power analysis to detect $\Delta \ge 0.11$:
- **Gate 1 (Candidate Generation):** `Dense` vs `BM25` vs `Hybrid RRF (k=60)` at `k ∈ {5, 8, 10}` (`Hybrid RRF @ 8` must hit `All-Gold Recall >= 0.90` and beat `Dense @ 5` by `>= +0.08`).
- **Gate 2 (Unit Selection + `win-1` Expansion at Matched Budget):** `RRF_prefix` vs `CrossEncoder (bge-reranker-base)` (`Direct+Supporting Recall >= 0.75`, `Precision >= 0.48`). This resolves retrieval vs. selection cleanly before touching `app/`.
