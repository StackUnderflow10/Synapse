import type { HealthResponse, PaperItem, QAResponse } from "./types";

const BASE = "";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${BASE}/api/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchPapers(): Promise<PaperItem[]> {
  const res = await fetch(`${BASE}/api/papers`);
  if (!res.ok) throw new Error(`Failed to fetch papers (${res.status})`);
  const data = await res.json();
  return data.papers ?? [];
}

export async function ingestArxiv(paperId: string): Promise<{ paper_id: string; chunks_indexed: number; status: string }> {
  const res = await fetch(`${BASE}/api/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paper_id: paperId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || "Ingestion failed");
  }
  return res.json();
}

export async function ingestPdf(file: File, paperId?: string): Promise<{ paper_id: string; chunks_indexed: number; status: string }> {
  const form = new FormData();
  form.append("file", file);
  if (paperId) form.append("paper_id", paperId);
  const res = await fetch(`${BASE}/api/ingest`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || "PDF ingestion failed");
  }
  return res.json();
}

export async function askQuestion(
  question: string,
  paperId: string | null,
  structuredQa: boolean | null
): Promise<QAResponse> {
  const body: { question: string; paper_id?: string; structured_qa?: boolean } = { question };
  if (paperId) body.paper_id = paperId;
  if (structuredQa !== null) body.structured_qa = structuredQa;
  const res = await fetch(`${BASE}/api/qa`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`QA request failed (${res.status})`);
  return res.json();
}
