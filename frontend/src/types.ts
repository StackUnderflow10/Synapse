export interface Citation {
  evidence_id: string;
  paper_id: string;
  section: string;
  page: number;
  chunk_id: string;
}

export interface QAResponse {
  answer: string;
  citations: Citation[];
  insufficient_evidence: boolean;
  citation_errors: string[];
  mode?: "legacy" | "structured" | null;
  latency_ms?: number | null;
}

export interface HealthResponse {
  status: string;
  structured_qa_enabled: boolean;
}

export interface PaperItem {
  paper_id: string;
  chunk_count: number;
  sections: string[];
  page_count: number;
}
