# Synapse

**A local-first research-paper RAG copilot built for traceable, paper-grounded answers.**

Synapse ingests academic PDFs (via arXiv ID or file upload), retrieves evidence using section-aware Hybrid RRF search, generates answers with inline `[E#]` citations mapped to exact paper/page/section/chunk metadata, and fails closed with an explicit abstention when the papers do not support an answer.

---

## Core Capabilities

- **V2 Section-Aware Retrieval Baseline:** Parses papers into prose chunks with full provenance (`paper_id`, `section`, `page`, `chunk_id`) and retrieves passages via **Dense + BM25 Hybrid Reciprocal Rank Fusion (RRF@8)** backed by ChromaDB.
- **Traceable Citations:** Every answer maps inline `[E#]` markers to verified retrieved chunks so claims can be audited against the source paper.
- **Fail-Closed Abstention:** Refuses to guess when evidence is missing, malformed, or fails citation/entity validation—never silently falling back to unverified free-text generation.
- **Feature-Flagged Structured QA (Experimental):** Includes a two-stage sufficiency-first pipeline (`SYNAPSE_STRUCTURED_QA_ENABLED=true`) with Pydantic JSON Schema constraints, exact substring quotation checks, deterministic entity/lexical relevance guards, and programmatic citation rendering.
- **Local-First Inference:** Runs locally using [Ollama](https://ollama.com/) (tested with `qwen2.5:3b`) with no external LLM API required.
- **Minimal Web Workspace:** React + TypeScript frontend (`frontend/`) with paper ingestion, per-paper scoping, interactive `[E#]` citation focus, and a toggle between Legacy and Experimental Structured QA modes.

---

## Project Status & Research Integrity

Synapse is under active development with strict separation between production defaults and experimental evaluations:

- **Default Retrieval:** V2 Hybrid RRF@8 prose retrieval is the fixed baseline. Experimental V3.1 structured table/equation sidecar extraction was evaluated and **not promoted** to default.
- **Default Generation:** The legacy citation-gated QA path remains the default (`SYNAPSE_STRUCTURED_QA_ENABLED=false`). Structured QA is integrated behind a feature flag and remains **experimental** until validated on a fresh, unseen confirmatory benchmark.
- **Benchmark Status:** Official Gate 1 on the frozen 5-paper / 60-question confirmatory benchmark **failed** (highlighting downstream generation and citation-support bottlenecks despite high retrieval coverage). Frozen preregistration (`benchmark-prereg-v1`) and human-evaluation snapshots (`benchmark/snapshots/human_review_20261220_v1/`) are kept immutable.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend API** | Python, FastAPI, Pydantic, Uvicorn (`app/api.py`) |
| **Vector Store & Retrieval** | ChromaDB, Dense Embeddings + BM25 Hybrid RRF |
| **Local LLM** | Ollama (`qwen2.5:3b`) |
| **Frontend** | React, TypeScript, Vite, GSAP (`frontend/`) |
| **Legacy Prototype UI** | Gradio (`app/main.py`) |

---

## Quick Start

### Prerequisites
- Python 3.10+ with a virtual environment (`.venv`)
- Node.js 18+ and `npm`
- [Ollama](https://ollama.com/) running locally with `qwen2.5:3b` pulled:
  ```bash
  ollama pull qwen2.5:3b
  ```

### 1. Start the FastAPI Backend
```powershell
# Activate venv and run FastAPI (set HF_HUB_OFFLINE=1 if embedding models are already cached)
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\uvicorn.exe app.api:app --host 127.0.0.1 --port 8000
```

Verify the backend is live at `[http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)`.

### 2. Start the React Frontend
```powershell
cd frontend
npm install
npm run dev -- --port 5173
```

Open `http://localhost:5173` in your browser.

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `SYNAPSE_STRUCTURED_QA_ENABLED` | `false` | Enables the experimental Phase 2.2 two-stage structured QA pipeline globally when set to `true` / `1`. |
| `HF_HUB_OFFLINE` | unset | Set to `1` to load cached Hugging Face embedding models without network calls. |

---

## API Endpoints

- `GET /api/health` — Returns backend status and the current `structured_qa_enabled` default.
- `GET /api/papers` — Lists indexed papers in ChromaDB with chunk/page/section counts.
- `POST /api/ingest` — Ingests a paper via arXiv ID or uploaded PDF into the V2 index.
- `POST /api/qa` — Runs grounded QA with optional `paper_id` scoping and `structured_qa` mode override. Returns the `QAResponse` contract (`answer`, `citations`, `insufficient_evidence`, `citation_errors`).

---

## Running Tests

### Backend Unit & API Suite
```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_qa.py tests/test_llm.py tests/test_qa_evaluation.py tests/test_structured_qa_integration.py tests/test_api.py -v
```

### Frontend Typecheck & Production Build
```powershell
cd frontend
npm run build
```

---

## Roadmap

- [x] V2 Hybrid RRF@8 retrieval baseline and frozen human-evaluation framework
- [x] Phase 2.2 structured QA pipeline integrated behind `SYNAPSE_STRUCTURED_QA_ENABLED`
- [x] Deterministic entity/lexical relevance checks for Stage A sufficiency validation
- [x] FastAPI backend (`app/api.py`) and minimal React + TypeScript frontend (`frontend/`)
- [ ] In-app evidence text inspector (view exact cited passage text on `[E#]` click)
- [ ] Multi-paper comparison and synthesis workflow
- [ ] Fresh unseen confirmatory benchmark with dual-reviewed inter-rater agreement
~~~~[cite: 1]
