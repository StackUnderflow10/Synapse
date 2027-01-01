# Structured Generation Integration Report

**Integration scope:** `app/config.py`, `app/generation/llm.py`, `app/generation/structured_qa.py`, `app/generation/qa.py`  
**Default state:** `SYNAPSE_STRUCTURED_QA_ENABLED=false` (existing free-text path preserved unchanged).  
**Smoke test output:** `benchmark/outputs/integration_smoke_1706_03762_20261230_162856/smoke_test_results.json`

---

## 1. Test Results (Mocked / Deterministic)

`.\.venv\Scripts\python.exe -m unittest tests/test_qa.py tests/test_llm.py tests/test_qa_evaluation.py tests/test_structured_qa_integration.py -v`
- **20 / 20 tests passed (`0.061s`)**, covering default flag off, flag on, Stage A rejection, unapproved Stage B EID rejection, invalid JSON, exceptions, NUL-byte sanitization, and existing `ResearchQA` / `LLMService` / evaluation tests.

---

## 2. `1706.03762` Smoke Test (`10` Answerable, `4` Unanswerable)

| Mode | Answerable Answered | Unanswerable Abstained | Mean Latency | Total Latency |
|---|---:|---:|---:|---:|
| `SYNAPSE_STRUCTURED_QA_ENABLED=false` | 7 / 10 | 3 / 4 | 2.88s | 40.30s |
| `SYNAPSE_STRUCTURED_QA_ENABLED=true` | 6 / 10 | 3 / 4 | 3.11s | 43.56s |

All `14/14` responses in both modes serialized cleanly into `QAResponse` without errors.
