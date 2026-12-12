"""
Isolated QA Answer-Generation & Citation Verification Evaluation Harness
(debug/run_qa_generation_eval.py).

Uses the 60-question benchmark (50 answerable, 10 unanswerable) and V2
paper-scoped Hybrid RRF@8 contexts from:
  benchmark/outputs/exploratory_paper_scoped_v2/gate1_v2_results.json

Saves all outputs exclusively under benchmark/outputs/qa_generation_exploratory/
and refuses to overwrite existing results.
"""
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.generation.llm import LLMService, LLMServiceError
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT
from app.schemas.answer import Citation, QAResponse
from benchmark.run_gate1 import resolve_pdf_for_paper
from benchmark.text_integrity import read_canonical_text
from benchmark.validate import validate_files
from debug.qa_citation_verifier import EVIDENCE_REF_RE, WORD_TOKEN_RE, verify_qa_response
from debug.run_paper_scoped_gate1_v2 import build_paper_chunks_v2

DEFAULT_V2_RESULTS = Path("benchmark/outputs/exploratory_paper_scoped_v2/gate1_v2_results.json")
DEFAULT_OUT_DIR = Path("benchmark/outputs/qa_generation_exploratory")
DEFAULT_PDF_DIR = Path("debug/paper_preflight/pdfs")
PROMPT_VERSION = "QA_SYSTEM_PROMPT_v1"


def _token_f1_against_expected(generated: str, expected: str) -> float:
    """Automatic lexical overlap proxy (not a substitute for human review)."""
    g_clean = EVIDENCE_REF_RE.sub("", generated).lower()
    g_toks = WORD_TOKEN_RE.findall(g_clean)
    e_toks = WORD_TOKEN_RE.findall(expected.lower())
    if not g_toks or not e_toks:
        return 0.0
    e_set = set(e_toks)
    g_set = set(g_toks)
    common = len(g_set & e_set)
    if common == 0:
        return 0.0
    prec = common / len(g_set)
    rec = common / len(e_set)
    return round(2 * prec * rec / (prec + rec), 4)


def build_qa_trace_from_llm(
    question: str,
    evidence_passages: list[dict],
    llm: LLMService,
    system_prompt: str = QA_SYSTEM_PROMPT,
) -> dict:
    """
    Run single-question grounded QA over pre-retrieved passages without touching ChromaDB.
    Preserves `raw_model_output` before citation gating alongside `post_gate_qa_response`
    and a distinct `generation_outcome` classification.
    """
    evidence_blocks = []
    evidence_map: dict[str, dict] = {}
    for idx, p in enumerate(evidence_passages, start=1):
        eid = f"E{idx}"
        evidence_map[eid] = {
            "chunk_id": p["chunk_id"],
            "paper_id": p["paper_id"],
            "section": p["section"],
            "subsection": p.get("subsection"),
            "page": p["page"],
            "evidence_text": p["evidence_text"],
        }
        sec_label = f"{p['section']} > {p['subsection']}" if p.get("subsection") else p["section"]
        evidence_blocks.append(
            f"\n[{eid}]\nPaper ID: {p['paper_id']}\nSection: {sec_label}\nPage: {p['page']}\n\nEvidence:\n{p['evidence_text']}\n"
        )

    user_prompt = (
        f"\nQUESTION:\n{question}\n\nAVAILABLE EVIDENCE:\n{''.join(evidence_blocks)}\n"
        "Answer using only the supplied evidence.\n"
    )

    try:
        raw_output = llm.generate(system_prompt, user_prompt).strip()
    except LLMServiceError as exc:
        resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=[f"LLMServiceError: {exc}"],
        ).model_dump()
        return {
            "raw_model_output": None,
            "post_gate_qa_response": resp,
            "generation_outcome": "execution_error",
            "evidence_map": evidence_map,
            "execution_error": str(exc),
        }

    if raw_output == INSUFFICIENT_EVIDENCE_RESPONSE:
        resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=[],
        ).model_dump()
        return {
            "raw_model_output": raw_output,
            "post_gate_qa_response": resp,
            "generation_outcome": "model_explicitly_abstained",
            "evidence_map": evidence_map,
            "execution_error": None,
        }

    refs = EVIDENCE_REF_RE.findall(raw_output)
    if not refs:
        resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=["The generated answer did not reference any evidence."],
        ).model_dump()
        return {
            "raw_model_output": raw_output,
            "post_gate_qa_response": resp,
            "generation_outcome": "rejected_missing_citations",
            "evidence_map": evidence_map,
            "execution_error": None,
        }

    used = []
    cit_errors = []
    for ref in refs:
        eid = f"E{ref}"
        if eid not in evidence_map:
            cit_errors.append(f"Unknown evidence reference [{eid}].")
        elif eid not in used:
            used.append(eid)

    if cit_errors:
        resp = QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=cit_errors,
        ).model_dump()
        return {
            "raw_model_output": raw_output,
            "post_gate_qa_response": resp,
            "generation_outcome": "rejected_invalid_evidence_ids",
            "evidence_map": evidence_map,
            "execution_error": None,
        }

    citations = [
        Citation(
            evidence_id=eid,
            paper_id=evidence_map[eid]["paper_id"],
            section=evidence_map[eid]["section"],
            page=evidence_map[eid]["page"],
            chunk_id=evidence_map[eid]["chunk_id"],
        )
        for eid in used
    ]
    resp = QAResponse(
        answer=raw_output,
        citations=citations,
        insufficient_evidence=False,
        citation_errors=[],
    ).model_dump()
    return {
        "raw_model_output": raw_output,
        "post_gate_qa_response": resp,
        "generation_outcome": "answered_with_citations",
        "evidence_map": evidence_map,
        "execution_error": None,
    }


def build_qa_response_from_llm(
    question: str,
    evidence_passages: list[dict],
    llm: LLMService,
    system_prompt: str = QA_SYSTEM_PROMPT,
) -> tuple[dict, dict[str, dict], str | None]:
    """Backwards-compatible wrapper returning (post_gate_qa_response, evidence_map, execution_error)."""
    trace = build_qa_trace_from_llm(question, evidence_passages, llm, system_prompt=system_prompt)
    return trace["post_gate_qa_response"], trace["evidence_map"], trace["execution_error"]


def run_qa_generation_evaluation(
    v2_results_path: str | Path = DEFAULT_V2_RESULTS,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
    llm: LLMService | None = None,
    top_k: int = 8,
) -> dict:
    """Evaluate answer generation and citation verification on the 60-question benchmark."""
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_path}")

    paper_paths = sorted(glob.glob("benchmark/papers/*.json"))
    val_errors, _ = validate_files(paper_paths, pilot=False)
    if val_errors:
        raise ValueError(f"Annotation validation failed: {val_errors}")

    v2_data = json.loads(Path(v2_results_path).read_text(encoding="utf-8"))
    hybrid_rankings = v2_data["rankings"]["hybrid_rrf"]
    mappings_by_qid = {m["id"]: m for m in v2_data["gold_chunk_mappings"]}

    chunks_by_id: dict[str, dict] = {}
    canonical_texts: dict[str, str] = {}
    questions_list: list[dict] = []

    for jp in paper_paths:
        pdata = json.loads(Path(jp).read_text(encoding="utf-8"))
        pid = pdata["paper_id"]
        canonical_texts[pid] = read_canonical_text(pdata["extracted_text_path"])
        pdf_path = resolve_pdf_for_paper(pid, Path(pdf_dir))
        _, pchunks = build_paper_chunks_v2(pid, pdf_path)
        for c in pchunks:
            chunks_by_id[c["chunk_id"]] = c
        for q in pdata["questions"]:
            questions_list.append({**q, "paper_id": pid})

    if len(questions_list) != 60:
        raise AssertionError(f"Expected 60 questions, found {len(questions_list)}")

    llm_service = llm if llm is not None else LLMService(model="qwen2.5:3b")

    per_question_results = []
    exec_errors = 0

    for q in questions_list:
        qid = q["id"]
        top_ranked = hybrid_rankings[qid][:top_k]
        passages = [chunks_by_id[item["chunk_id"]] for item in top_ranked]
        trace = build_qa_trace_from_llm(q["question"], passages, llm_service)
        qa_resp = trace["post_gate_qa_response"]
        ev_map = trace["evidence_map"]
        exec_err = trace["execution_error"]
        if exec_err is not None:
            exec_errors += 1

        ver = verify_qa_response(qa_resp, ev_map, canonical_texts_by_paper=canonical_texts)

        gold_cids = set()
        for sp in mappings_by_qid[qid]["mapped_spans"]:
            gold_cids.update(sp["matched_chunk_ids"])
        cited_cids = {c["chunk_id"] for c in qa_resp["citations"]}

        row = {
            "id": qid,
            "paper_id": q["paper_id"],
            "type": q["type"],
            "answerable": q["answerable"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "retrieved_chunk_ids": [p["chunk_id"] for p in passages],
            "raw_model_output": trace["raw_model_output"],
            "post_gate_qa_response": qa_resp,
            "qa_response": qa_resp,
            "generation_outcome": trace["generation_outcome"],
            "execution_error": exec_err,
            "citation_verification": ver,
            "gold_chunk_overlap": len(gold_cids & cited_cids) > 0 if q["answerable"] else None,
            "automatic_token_f1": (
                _token_f1_against_expected(qa_resp["answer"], q["expected_answer"])
                if q["answerable"] and not qa_resp["insufficient_evidence"]
                else 0.0
            ),
        }
        per_question_results.append(row)

    ans_rows = [r for r in per_question_results if r["answerable"]]
    unans_rows = [r for r in per_question_results if not r["answerable"]]

    n_ans_answered = sum(1 for r in ans_rows if not r["qa_response"]["insufficient_evidence"])
    n_ans_all_supported = sum(
        1 for r in ans_rows if not r["qa_response"]["insufficient_evidence"] and r["citation_verification"]["all_claims_supported"]
    )
    n_unans_abstained = sum(1 for r in unans_rows if r["qa_response"]["insufficient_evidence"])
    n_unans_false_answer = len(unans_rows) - n_unans_abstained

    summary = {
        "experiment_type": "qa_generation_exploratory",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "model": getattr(llm_service, "model", "unknown"),
        "generation_options": getattr(llm_service, "options", {}),
        "prompt_version": PROMPT_VERSION,
        "retrieval_source": str(v2_results_path).replace("\\", "/"),
        "retrieval_top_k": top_k,
        "n_total_questions": len(per_question_results),
        "n_answerable": len(ans_rows),
        "n_unanswerable": len(unans_rows),
        "n_execution_errors": exec_errors,
        "answerable_metrics_automatic": {
            "answered_count": n_ans_answered,
            "abstained_count": len(ans_rows) - n_ans_answered,
            "all_claims_verified_count": n_ans_all_supported,
            "total_claims": sum(r["citation_verification"]["n_claims"] for r in ans_rows),
            "supported_claims": sum(r["citation_verification"]["n_supported_claims"] for r in ans_rows),
            "unsupported_claims": sum(r["citation_verification"]["n_unsupported_claims"] for r in ans_rows),
            "fabricated_quotes": sum(r["citation_verification"]["n_fabricated_quotes"] for r in ans_rows),
            "mean_token_f1_proxy": round(sum(r["automatic_token_f1"] for r in ans_rows) / len(ans_rows), 4),
        },
        "unanswerable_metrics_automatic": {
            "correct_abstention_count": n_unans_abstained,
            "abstention_rate": round(n_unans_abstained / len(unans_rows), 4),
            "false_answer_count": n_unans_false_answer,
            "unsupported_claims": sum(r["citation_verification"]["n_unsupported_claims"] for r in unans_rows),
        },
        "note": (
            "Automatic citation verification and token-F1 proxy only; manual human review is "
            "required for semantic answer correctness."
        ),
    }

    payload = {"summary": summary, "per_question": per_question_results}
    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "qa_eval_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_summary = [
        "# Exploratory QA Generation & Citation Verification Summary",
        "",
        f"- **Model:** `{summary['model']}` (`{summary['generation_options']}`)",
        f"- **Prompt:** `{PROMPT_VERSION}` | **Retrieval:** `hybrid_rrf@{top_k}` (V2 paper-scoped)",
        f"- **Questions:** `{summary['n_total_questions']}` (`{summary['n_answerable']}` answerable, `{summary['n_unanswerable']}` unanswerable)",
        f"- **Execution errors:** `{exec_errors}`",
        "",
        "> **Note:** Metrics below are automatic checks (schema, quote/number/metadata verification, and token-F1 proxy), not human ground-truth judgment.",
        "",
        "## Answerable Questions (50)",
        f"- **Answered (non-abstention):** `{n_ans_answered}/50`",
        f"- **All claims verified:** `{n_ans_all_supported}/50`",
        f"- **Claims supported / unsupported:** `{summary['answerable_metrics_automatic']['supported_claims']}` / `{summary['answerable_metrics_automatic']['unsupported_claims']}`",
        f"- **Fabricated quotes:** `{summary['answerable_metrics_automatic']['fabricated_quotes']}`",
        f"- **Mean token-F1 proxy:** `{summary['answerable_metrics_automatic']['mean_token_f1_proxy']:.4f}`",
        "",
        "## Unanswerable Questions (10)",
        f"- **Correct abstentions:** `{n_unans_abstained}/10` (`{summary['unanswerable_metrics_automatic']['abstention_rate']:.4f}`)",
        f"- **False answers:** `{n_unans_false_answer}/10`",
    ]
    (out_path / "qa_eval_summary.md").write_text("\n".join(md_summary) + "\n", encoding="utf-8")

    cit_lines = [
        "# Citation Verification Report",
        "",
        "| Question ID | Answerable | Execution Error | Claims (Supported / Total) | Fabricated Quotes | Metadata Errors |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in per_question_results:
        cv = r["citation_verification"]
        err_short = (r["execution_error"] or "None")[:60]
        cit_lines.append(
            f"| `{r['id']}` | `{r['answerable']}` | `{err_short}` | "
            f"{cv['n_supported_claims']} / {cv['n_claims']} | {cv['n_fabricated_quotes']} | {cv['n_metadata_errors']} |"
        )
    (out_path / "citation_verification_report.md").write_text("\n".join(cit_lines) + "\n", encoding="utf-8")

    return payload


if __name__ == "__main__":
    res = run_qa_generation_evaluation()
    print(json.dumps(res["summary"], indent=2))
