import React, { useEffect, useRef, useState } from "react";
import { askQuestion, fetchHealth, fetchPapers, ingestArxiv, ingestPdf } from "./api";
import ResearchBackdrop from "./components/ResearchBackdrop";
import type { PaperItem, QAResponse } from "./types";

const STARTER_PROMPTS = [
  "Encoder & decoder layer count?",
  "Optimizer & beta hyperparameters?",
  "Does the Transformer use RoPE?",
];

function renderAnswerWithBadges(
  text: string,
  onSelectEvidence: (eid: string) => void
): React.ReactNode[] {
  const parts = text.split(/(\[E\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(E\d+)\]$/);
    if (match) {
      const eid = match[1];
      return (
        <button
          key={`${eid}-${idx}`}
          type="button"
          className="eid-pill"
          onClick={() => onSelectEvidence(eid)}
          title={`Jump to citation ${eid}`}
        >
          {eid}
        </button>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export default function App() {
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [defaultStructured, setDefaultStructured] = useState<boolean>(false);
  const [modeOverride, setModeOverride] = useState<boolean | null>(null);
  const [railOpen, setRailOpen] = useState<boolean>(true);
  const [ingestTab, setIngestTab] = useState<"arxiv" | "pdf">("arxiv");

  const [papers, setPapers] = useState<PaperItem[]>([]);
  const [selectedPaper, setSelectedPaper] = useState<string | null>(null);

  const [arxivInput, setArxivInput] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [question, setQuestion] = useState("");
  const [submittedQuestion, setSubmittedQuestion] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const [qaError, setQaError] = useState<string | null>(null);
  const [result, setResult] = useState<QAResponse | null>(null);
  const [activeEid, setActiveEid] = useState<string | null>(null);
  const [pulseKey, setPulseKey] = useState<number>(0);
  const [detailsOpen, setDetailsOpen] = useState<boolean>(false);

  const effectiveStructured = modeOverride !== null ? modeOverride : defaultStructured;
  const isActive = Boolean(asking || result || qaError);

  async function refreshStatusAndPapers() {
    try {
      const h = await fetchHealth();
      setBackendOnline(h.status === "ok");
      setDefaultStructured(Boolean(h.structured_qa_enabled));
    } catch {
      setBackendOnline(false);
    }
    try {
      const list = await fetchPapers();
      setPapers(list);
    } catch {
      // Backend offline
    }
  }

  useEffect(() => {
    refreshStatusAndPapers();
  }, []);

  async function handleIngestSubmit(e: React.FormEvent) {
    e.preventDefault();
    const id = arxivInput.trim();
    if (!id) return;
    setIngesting(true);
    setIngestStatus(null);
    try {
      const res = await ingestArxiv(id);
      setIngestStatus(`Indexed ${res.paper_id} (${res.chunks_indexed} chunks)`);
      setArxivInput("");
      await refreshStatusAndPapers();
    } catch (err) {
      setIngestStatus(err instanceof Error ? err.message : "Ingestion failed");
    } finally {
      setIngesting(false);
    }
  }

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setIngesting(true);
    setIngestStatus(null);
    try {
      const res = await ingestPdf(file);
      setIngestStatus(`Indexed ${res.paper_id} (${res.chunks_indexed} chunks)`);
      await refreshStatusAndPapers();
    } catch (err) {
      setIngestStatus(err instanceof Error ? err.message : "PDF upload failed");
    } finally {
      setIngesting(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function submitQuery(rawQuery: string) {
    const q = rawQuery.trim();
    if (!q || asking) return;
    setQuestion(q);
    setSubmittedQuestion(q);
    setAsking(true);
    setQaError(null);
    setActiveEid(null);
    setDetailsOpen(false);
    try {
      const res = await askQuestion(q, selectedPaper, modeOverride);
      setResult(res);
    } catch (err) {
      setQaError(err instanceof Error ? err.message : "Request failed");
      setResult(null);
    } finally {
      setAsking(false);
    }
  }

  function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    submitQuery(question);
  }

  function handleReset() {
    setQuestion("");
    setSubmittedQuestion(null);
    setResult(null);
    setQaError(null);
    setActiveEid(null);
    setDetailsOpen(false);
  }

  function handleSelectEvidence(eid: string) {
    setActiveEid(eid);
    setPulseKey((k) => k + 1);
    const el = document.getElementById(`citation-${eid}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  return (
    <div className={`shell ${railOpen ? "rail-open" : "rail-closed"}`}>
      <aside className="rail" aria-hidden={!railOpen}>
        <div className="rail-inner">
          <div className="brand">
            <span className="wordmark">Synapse</span>
            <span
              className={`status-dot ${backendOnline ? "online" : "offline"}`}
              title={backendOnline ? "Backend online" : "Backend offline"}
            />
          </div>

          <section className="rail-section">
            <div className="section-label">Ingest Paper</div>
            <div className="segmented segmented-2" data-index={ingestTab === "arxiv" ? 0 : 1}>
              <span className="segmented-thumb" aria-hidden="true" />
              <button
                type="button"
                className={`segmented-btn ${ingestTab === "arxiv" ? "active" : ""}`}
                onClick={() => setIngestTab("arxiv")}
              >
                arXiv ID
              </button>
              <button
                type="button"
                className={`segmented-btn ${ingestTab === "pdf" ? "active" : ""}`}
                onClick={() => setIngestTab("pdf")}
              >
                Upload PDF
              </button>
            </div>

            {ingestTab === "arxiv" ? (
              <form onSubmit={handleIngestSubmit} className="ingest-form">
                <input
                  type="text"
                  value={arxivInput}
                  onChange={(e) => setArxivInput(e.target.value)}
                  placeholder="e.g. 1706.03762"
                  className="input mono"
                  disabled={ingesting}
                />
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={ingesting || !arxivInput.trim()}
                >
                  {ingesting ? "Indexing…" : "Add Paper"}
                </button>
              </form>
            ) : (
              <div className="ingest-form">
                <button
                  type="button"
                  className="btn btn-upload"
                  disabled={ingesting}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {ingesting ? "Indexing PDF…" : "Choose PDF File"}
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="application/pdf"
                  hidden
                  onChange={handleFileChange}
                />
              </div>
            )}
            {ingestStatus && <div className="ingest-note mono">{ingestStatus}</div>}
          </section>

          <section className="rail-section rail-grow">
            <div className="section-label">Indexed Papers</div>
            <div className="paper-list">
              <button
                type="button"
                className={`paper-item ${selectedPaper === null ? "active" : ""}`}
                onClick={() => setSelectedPaper(null)}
              >
                <span className="paper-id">All Papers</span>
                <span className="paper-meta mono">{papers.length}</span>
              </button>
              {papers.map((p) => (
                <button
                  key={p.paper_id}
                  type="button"
                  className={`paper-item ${selectedPaper === p.paper_id ? "active" : ""}`}
                  onClick={() => setSelectedPaper(p.paper_id)}
                >
                  <span className="paper-id mono">{p.paper_id}</span>
                  <span className="paper-meta mono">{p.chunk_count}c</span>
                </button>
              ))}
              {papers.length === 0 && (
                <div className="empty-hint">No papers indexed yet.</div>
              )}
            </div>
          </section>

          <section className="rail-section rail-footer">
            <div className="section-label">QA Mode</div>
            <div
              className="segmented segmented-2"
              data-index={effectiveStructured ? 1 : 0}
              role="group"
              aria-label="QA generation mode"
            >
              <span className="segmented-thumb" aria-hidden="true" />
              <button
                type="button"
                className={`segmented-btn ${!effectiveStructured ? "active" : ""}`}
                onClick={() => setModeOverride(false === defaultStructured ? null : false)}
              >
                Legacy QA
              </button>
              <button
                type="button"
                className={`segmented-btn ${effectiveStructured ? "active" : ""}`}
                onClick={() => setModeOverride(true === defaultStructured ? null : true)}
              >
                Structured
              </button>
            </div>
          </section>
        </div>
      </aside>

      <main className="workspace">
        <ResearchBackdrop isActive={isActive} />
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn"
              onClick={() => setRailOpen((v) => !v)}
              aria-label={railOpen ? "Collapse sidebar" : "Expand sidebar"}
              title={railOpen ? "Collapse sidebar" : "Expand sidebar"}
            >
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <rect x="2" y="2.5" width="12" height="11" rx="2" stroke="currentColor" strokeWidth="1.25" />
                <line x1="6" y1="2.5" x2="6" y2="13.5" stroke="currentColor" strokeWidth="1.25" />
              </svg>
            </button>
            {!railOpen && <span className="wordmark topbar-wordmark">Synapse</span>}
          </div>

          {isActive && (
            <button type="button" className="btn-reset" onClick={handleReset}>
              New Query
            </button>
          )}
        </header>

        <div className={`stage ${isActive ? "stage-active" : "stage-hero"}`}>
          <div className="stage-inner">
            <div className={`hero-copy ${isActive ? "collapsed" : ""}`}>
              <h1 className="hero-title">Ask your papers.</h1>
              <p className="hero-sub">
                Grounded answers with verifiable passage citations and fail-closed abstention.
              </p>
            </div>

            <form onSubmit={handleAsk} className={`composer ${isActive ? "composer-docked" : ""}`}>
              <span className="scope-pill mono" title="Active paper scope">
                {selectedPaper ?? "All Papers"}
              </span>
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder={
                  selectedPaper
                    ? `Ask a grounded question about ${selectedPaper}…`
                    : "Ask a grounded question across indexed papers…"
                }
                className="composer-input"
                disabled={asking}
              />
              <button
                type="submit"
                className="submit-btn"
                disabled={asking || !question.trim()}
                aria-label="Submit question"
                title="Ask"
              >
                <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path
                    d="M3.5 8h9m0 0L8.5 4m4 4-4 4"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>
            </form>

            {!isActive && (
              <div className="starter-row">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="starter-chip"
                    onClick={() => submitQuery(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}

            {qaError && (
              <div className="banner banner-error enter-1">
                <strong>Request Error</strong>
                <p className="banner-body">{qaError}</p>
              </div>
            )}

            {asking && (
              <section className="panel loading-panel enter-1">
                <div className="thinking-pill">
                  <span className="breathing-dot" aria-hidden="true" />
                  <span>
                    Retrieving evidence &amp; synthesizing ({effectiveStructured ? "structured" : "legacy"})…
                  </span>
                </div>
                <div className="skeleton-stack" aria-hidden="true">
                  <div className="skeleton-line w-92" />
                  <div className="skeleton-line w-78" />
                  <div className="skeleton-line w-56" />
                </div>
              </section>
            )}

            {result && !asking && (
              <div className="result-stack">
                {submittedQuestion && (
                  <div className="active-question enter-1">{submittedQuestion}</div>
                )}

                {result.insufficient_evidence ? (
                  <section className="banner banner-amber enter-2">
                    <div className="banner-head">
                      <span className="banner-title">Insufficient Evidence</span>
                      <span className="meta-strip mono">
                        {result.mode ?? (effectiveStructured ? "structured" : "legacy")}
                        {result.latency_ms != null ? ` · ${result.latency_ms.toFixed(0)} ms` : ""}
                      </span>
                    </div>
                    <p className="banner-body">{result.answer}</p>
                    {result.citation_errors.length > 0 && (
                      <div className="drawer">
                        <button
                          type="button"
                          className="drawer-toggle mono"
                          onClick={() => setDetailsOpen((o) => !o)}
                          aria-expanded={detailsOpen}
                        >
                          <span>Details ({result.citation_errors.length})</span>
                          <span className={`drawer-caret ${detailsOpen ? "open" : ""}`}>▾</span>
                        </button>
                        <div className={`drawer-content ${detailsOpen ? "open" : ""}`}>
                          <ul className="mono error-list">
                            {result.citation_errors.map((err, i) => (
                              <li key={i}>{err}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    )}
                  </section>
                ) : (
                  <section className="panel enter-2">
                    <div className="panel-head">
                      <h2 className="card-title">Answer</h2>
                      <span className="meta-strip mono">
                        {result.mode ?? (effectiveStructured ? "structured" : "legacy")}
                        {result.latency_ms != null ? ` · ${result.latency_ms.toFixed(0)} ms` : ""}
                      </span>
                    </div>
                    <div className="answer-text">
                      {renderAnswerWithBadges(result.answer, handleSelectEvidence)}
                    </div>
                  </section>
                )}

                <section className="panel enter-3">
                  <div className="panel-head">
                    <h2 className="card-title">Citations ({result.citations.length})</h2>
                  </div>
                  {result.citations.length === 0 ? (
                    <div className="empty-hint">No citations attached to this response.</div>
                  ) : (
                    <div className="citation-list">
                      {result.citations.map((c) => {
                        const isHit = activeEid === c.evidence_id;
                        return (
                          <div
                            key={`${c.evidence_id}-${isHit ? pulseKey : 0}`}
                            id={`citation-${c.evidence_id}`}
                            className={`citation-row ${isHit ? "highlighted pulse" : ""}`}
                          >
                            <span className="eid-pill static">{c.evidence_id}</span>
                            <span className="cit-cell mono">{c.paper_id}</span>
                            <span className="cit-cell mono muted">{c.section}</span>
                            <span className="cit-cell mono">p. {c.page}</span>
                            <span className="cit-cell mono muted cit-chunk">{c.chunk_id}</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </section>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
