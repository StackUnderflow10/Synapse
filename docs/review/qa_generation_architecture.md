# Synapse QA Generation & Citation Architecture Report

## 1. End-to-End Question Flow (Retrieval to Final Answer)

1. **Retrieval (`app/retrieval/retriever.py` -> `PaperRetriever.retrieve`):**
   - Queries `PaperVectorStore.search(query, top_k=5)` and returns a list of passage dicts (`chunk_id`, `text`, `metadata` containing `paper_id`, `section`, `page`, and `distance`).
2. **Evidence Framing (`app/generation/qa.py` -> `ResearchQA.answer`):**
   - Assigns sequential identifiers `E1..Ek` to retrieved passages, builds `evidence_map` (`chunk_id` + `metadata`), and formats each passage with `Paper ID`, `Section`, `Page`, and `Evidence` into `user_prompt`.
   - Rejects any passage missing `chunk_id` by returning `insufficient_evidence=True`.
3. **LLM Generation (`app/generation/llm.py` -> `LLMService.generate`):**
   - Calls local `ollama.Client.chat` with `model="qwen2.5:3b"` and deterministic defaults (`temperature=0.1`, `top_p=0.9`, `num_predict=512`, `repeat_penalty=1.1`, `seed=42`).
   - Uses `QA_SYSTEM_PROMPT` (`app/generation/prompts.py`), which enforces evidence-only answering, `[E#]` inline citations after factual claims, and exact-string abstention (`INSUFFICIENT_EVIDENCE_RESPONSE`).
4. **Citation Extraction & Output Validation (`app/generation/qa.py` + `app/schemas/answer.py`):**
   - Checks exact equality `answer == INSUFFICIENT_EVIDENCE_RESPONSE` for abstention.
   - Extracts `[E(\d+)]` references via regex; rejects answers with zero references or unknown `[E#]` IDs by falling back to `_insufficient_response(citation_errors)`.
   - Maps valid `[E#]` IDs to `Citation(evidence_id, paper_id, section, page, chunk_id)` inside `QAResponse` (`ConfigDict(extra="forbid")`).

---

## 2. What Works vs. What Is Incomplete

### Working Components
- **Strict Output Schema:** `QAResponse` and `Citation` (`app/schemas/answer.py`) enforce Pydantic field types and `extra="forbid"`.
- **Evidence-ID Integrity:** `ResearchQA.answer()` blocks unknown `[E#]` tags and answers lacking any `[E#]` reference.
- **Explicit Abstention Contract:** `QA_SYSTEM_PROMPT` defines `INSUFFICIENT_EVIDENCE_RESPONSE` cleanly.
- **Reproducible LLM Client:** `LLMService` pins `seed=42`, `temperature=0.1`, and `num_predict=512`.
- **Snapshot Citation Audit (`app/evaluation/qa_evaluator.py`):** `validate_citations_against_snapshot` and `compute_source_alignment` check cited `chunk_id`s and metadata against a JSON snapshot.

### Incomplete / Missing Components
1. **No Claim-Level Verification:** `ResearchQA` checks only that `[E#]` exists in `evidence_map`, not whether each factual sentence is actually supported by its cited passage or introduces unsupported numbers/entities.
2. **No Quote Verification:** Neither `ResearchQA` nor `QAEvaluator` verifies quoted substrings against canonical extracted text (`benchmark/extracted/<paper_id>.txt`) or V2 `evidence_text`.
3. **No Page/Section/Paper Attribution Guard for Claims:** If a claim cites `[E1]` while stating a wrong paper, page, or number not present in `[E1]`, `ResearchQA` currently accepts it.
4. **Empty `app/evaluation/answer_metrics.py` & Single-Paper Scope:** `app/evaluation/answer_metrics.py` is empty, and `QAEvaluator` was built for a 10-question single-paper snapshot rather than the 60-question, 5-paper Gate 1 benchmark (including 10 unanswerable questions).
5. **Context Expansion / Multi-Chunk Synthesis:** `ResearchQA` uses `top_k=5` without subsection/window expansion, which can omit supporting context for multi-span questions.
