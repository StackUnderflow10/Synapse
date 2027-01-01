"""
Synapse FastAPI Backend (app/api.py).

Production vertical slice reusing existing V2 ingestion, ChromaDB vector store,
PaperRetriever, and ResearchQA (with SYNAPSE_STRUCTURED_QA_ENABLED=false default).
Leaves `app/main.py` (Gradio prototype) intact.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import chromadb
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import CHROMA_DIR, PAPERS_DIR, is_structured_qa_enabled
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from app.generation.qa import ResearchQA
from app.ingestion.arxiv_client import ArxivClient
from app.ingestion.chunker_v2 import PaperChunkerV2
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser_v2 import SectionParserV2
from app.retrieval.retriever import PaperRetriever
from app.retrieval.vector_store import PaperVectorStore
from app.schemas.answer import QAResponse

COLLECTION_NAME = "research_papers"

app = FastAPI(title="Synapse API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazily initialized shared retriever so importing app.api does not load BGE immediately
_retriever_cache: PaperRetriever | None = None


def get_retriever() -> PaperRetriever:
    global _retriever_cache
    if _retriever_cache is None:
        _retriever_cache = PaperRetriever()
    return _retriever_cache


class _PaperScopedRetriever:
    """Thin adapter adding optional `paper_id` ChromaDB filtering without modifying PaperRetriever."""

    def __init__(self, base: PaperRetriever, paper_id: str | None = None):
        self.base = base
        self.paper_id = paper_id

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.paper_id:
            return self.base.retrieve(query, top_k=top_k)
        query_embedding = self.base.store.embedding_service.embed_query(query)
        results = self.base.store.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"paper_id": self.paper_id},
        )
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        return [
            {
                "chunk_id": ids[i],
                "text": docs[i],
                "metadata": metas[i],
                "distance": dists[i] if i < len(dists) else None,
            }
            for i in range(len(ids))
        ]


class QARequest(BaseModel):
    question: str = Field(..., min_length=1)
    paper_id: str | None = None
    structured_qa: bool | None = None


class QAApiResponse(QAResponse):
    """Backward-compatible extension of QAResponse with optional runtime metadata."""

    mode: str | None = None
    latency_ms: float | None = None


def _list_indexed_papers() -> list[dict[str, Any]]:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    grouped: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        pid = str(meta.get("paper_id") or "").strip()
        if not pid:
            continue
        entry = grouped.setdefault(
            pid,
            {"paper_id": pid, "chunk_count": 0, "sections": set(), "pages": set()},
        )
        entry["chunk_count"] += 1
        if meta.get("section"):
            entry["sections"].add(str(meta["section"]))
        if meta.get("page") is not None:
            entry["pages"].add(int(meta["page"]))

    return [
        {
            "paper_id": pid,
            "chunk_count": info["chunk_count"],
            "sections": sorted(info["sections"]),
            "page_count": len(info["pages"]),
        }
        for pid, info in sorted(grouped.items())
    ]


def _ingest_pdf_v2(paper_id: str, pdf_path: str | Path) -> int:
    pages = PDFParser().parse(str(pdf_path))
    sections = SectionParserV2().organize(pages)
    chunks = PaperChunkerV2().create_chunks(paper_id, sections)
    store = PaperVectorStore(collection_name=COLLECTION_NAME)
    store.add_chunks(chunks)
    return len(chunks)


def _ingest_arxiv_v2(paper_id_or_url: str) -> tuple[str, int]:
    paper = ArxivClient().download_paper(paper_id_or_url)
    pid = str(paper.get("paper_id") or paper_id_or_url).strip()
    count = _ingest_pdf_v2(pid, paper["pdf_path"])
    return pid, count


def _safe_paper_id_from_filename(filename: str) -> str:
    stem = Path(filename or "uploaded_paper").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "uploaded_paper"


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "structured_qa_enabled": is_structured_qa_enabled(),
    }


@app.get("/api/papers")
def papers() -> dict[str, Any]:
    try:
        items = _list_indexed_papers()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read paper index: {exc}") from exc
    return {"papers": items}


@app.post("/api/ingest")
async def ingest_paper(request: Request) -> dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()
    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file") or form.get("pdf")
            form_pid = str(form.get("paper_id") or "").strip()
            if upload is not None and hasattr(upload, "read"):
                raw_bytes = await upload.read()
                if not raw_bytes:
                    raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
                pid = form_pid or _safe_paper_id_from_filename(getattr(upload, "filename", "paper.pdf"))
                target_path = PAPERS_DIR / f"{pid}.pdf"
                target_path.write_bytes(raw_bytes)
                count = _ingest_pdf_v2(pid, target_path)
                return {"paper_id": pid, "chunks_indexed": count, "status": "ok"}
            if form_pid:
                pid, count = _ingest_arxiv_v2(form_pid)
                return {"paper_id": pid, "chunks_indexed": count, "status": "ok"}
            raise HTTPException(status_code=400, detail="Provide an arXiv paper_id or a PDF file.")

        body = await request.json()
        raw_pid = str((body or {}).get("paper_id") or "").strip()
        if not raw_pid:
            raise HTTPException(status_code=400, detail="Missing 'paper_id' in request body.")
        pid, count = _ingest_arxiv_v2(raw_pid)
        return {"paper_id": pid, "chunks_indexed": count, "status": "ok"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/api/qa", response_model=QAApiResponse)
def qa_endpoint(req: QARequest) -> dict[str, Any]:
    use_structured = (
        req.structured_qa
        if req.structured_qa is not None
        else is_structured_qa_enabled()
    )
    mode = "structured" if use_structured else "legacy"
    t0 = time.perf_counter()

    try:
        base_retriever = get_retriever()
        scoped_retriever = _PaperScopedRetriever(base_retriever, paper_id=req.paper_id)
        qa = ResearchQA(retriever=scoped_retriever, structured_qa_enabled=use_structured)
        result = qa.answer(req.question.strip())
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return QAApiResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=[f"QA service error: {exc}"],
            mode=mode,
            latency_ms=latency_ms,
        ).model_dump()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return QAApiResponse(
        **result,
        mode=mode,
        latency_ms=latency_ms,
    ).model_dump()
