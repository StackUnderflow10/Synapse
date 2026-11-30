import json
import re
from pathlib import Path

from app.generation.llm import LLMService, LLMServiceError
from app.generation.qa import ResearchQA

DATASET_CAVEATS = {
    "qa_07": (
        "Evidence scope note: chunk_12 mentions three types of regularization, "
        "but supplied evidence details only two (Residual Dropout and Label Smoothing). "
        "Do not invent the third."
    ),
    "qa_08": (
        "Source discrepancy: EN-FR BLEU is reported as 41.8 in Abstract/Table 2 "
        "and 41.0 in Section 6.1 prose. Flagged for human review; do not penalize "
        "answers that acknowledge the discrepancy."
    ),
    "qa_09": (
        "Metadata note: Table 4 chunk_17 has stored section='training' in the "
        "Condition B snapshot; preserved as-is without relabeling."
    ),
}

JUDGE_SYSTEM_PROMPT = """You are a strict, provisional evaluation judge for a research-paper QA system.
Assess the GENERATED ANSWER against the QUESTION, REQUIRED FACTS, and SUPPLIED EVIDENCE ONLY.

Rules:
1. Evaluate each required fact strictly against what is stated in the GENERATED ANSWER.
2. Identify any claims in the GENERATED ANSWER that are NOT supported by the SUPPLIED EVIDENCE.
3. Assess whether the citations in the GENERATED ANSWER semantically support the claims made.
4. Do NOT use external knowledge.
5. Return ONLY a single valid JSON object matching this exact schema:
{
  "required_facts_assessment": [
    {"fact": "<exact required fact>", "covered": true, "explanation": "<short reason>"}
  ],
  "unsupported_claims": ["<unsupported claim or empty list>"],
  "supported_by_supplied_evidence": true,
  "semantic_citation_correct": true,
  "notes": "<brief review note>"
}
"""


def load_qa_dataset(dataset_path):
    """Load the QA evaluation dataset JSON list."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("QA dataset must be a JSON list of examples.")
    return data


def load_chunk_snapshot(snapshot_path):
    """Load Condition B chunk snapshot into a dict keyed by chunk_id."""
    with open(snapshot_path, encoding="utf-8") as f:
        chunks = json.load(f)
    if not isinstance(chunks, list):
        raise ValueError("Chunk snapshot must be a JSON list.")
    return {chunk["id"]: chunk for chunk in chunks}


def validate_citations_against_snapshot(citations, snapshot_chunks):
    """
    Validate cited chunk IDs and metadata against the Condition B snapshot.
    """
    valid_chunk_ids = []
    missing_chunk_ids = []
    metadata_mismatches = []

    for cit in citations or []:
        cid = cit.get("chunk_id")
        if cid not in snapshot_chunks:
            missing_chunk_ids.append(cid)
            continue

        valid_chunk_ids.append(cid)
        snap_meta = snapshot_chunks[cid].get("metadata", {})
        for field in ("paper_id", "section", "page"):
            if cit.get(field) != snap_meta.get(field):
                metadata_mismatches.append(
                    f"{cid}: field '{field}' cited={cit.get(field)!r} vs snapshot={snap_meta.get(field)!r}"
                )

    return {
        "valid_snapshot_chunk_ids": valid_chunk_ids,
        "missing_snapshot_chunk_ids": missing_chunk_ids,
        "snapshot_metadata_mismatches": metadata_mismatches,
        "all_cited_in_snapshot": len(missing_chunk_ids) == 0,
    }


def compute_source_alignment(citations, supporting_evidence):
    """
    Compare cited chunk IDs against expected supporting_evidence chunk IDs.
    Measures source alignment only (distinct from semantic citation correctness).
    """
    cited_ids = list(
        dict.fromkeys(c["chunk_id"] for c in (citations or []) if c.get("chunk_id"))
    )
    expected_ids = list(
        dict.fromkeys(
            e["chunk_id"] for e in (supporting_evidence or []) if e.get("chunk_id")
        )
    )
    aligned_ids = [cid for cid in cited_ids if cid in expected_ids]

    source_precision = len(aligned_ids) / len(cited_ids) if cited_ids else None
    source_recall = len(aligned_ids) / len(expected_ids) if expected_ids else None

    return {
        "cited_chunk_ids": cited_ids,
        "expected_chunk_ids": expected_ids,
        "aligned_chunk_ids": aligned_ids,
        "source_precision": source_precision,
        "source_recall": source_recall,
        "exact_source_match": set(cited_ids) == set(expected_ids),
    }


def parse_judge_output(raw_text, required_facts):
    """
    Safely parse structured JSON from the provisional LLM judge.
    Returns a normalized dict with status='valid' or status='malformed_output'.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "judge_status": "malformed_output",
            "judge_error": "Judge returned empty output.",
            "raw_judge_output": raw_text,
            "required_facts_assessment": [],
            "facts_covered_count": None,
            "facts_total_count": len(required_facts),
            "facts_coverage_rate": None,
            "unsupported_claims": [],
            "supported_by_supplied_evidence": None,
            "semantic_citation_correct": None,
            "notes": None,
        }

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return {
            "judge_status": "malformed_output",
            "judge_error": f"JSONDecodeError: {exc}",
            "raw_judge_output": raw_text,
            "required_facts_assessment": [],
            "facts_covered_count": None,
            "facts_total_count": len(required_facts),
            "facts_coverage_rate": None,
            "unsupported_claims": [],
            "supported_by_supplied_evidence": None,
            "semantic_citation_correct": None,
            "notes": None,
        }

    if not isinstance(parsed, dict):
        return {
            "judge_status": "malformed_output",
            "judge_error": "Judge JSON root is not an object.",
            "raw_judge_output": raw_text,
            "required_facts_assessment": [],
            "facts_covered_count": None,
            "facts_total_count": len(required_facts),
            "facts_coverage_rate": None,
            "unsupported_claims": [],
            "supported_by_supplied_evidence": None,
            "semantic_citation_correct": None,
            "notes": None,
        }

    facts_list = parsed.get("required_facts_assessment")
    unsupported = parsed.get("unsupported_claims")
    supported = parsed.get("supported_by_supplied_evidence")
    semantic_cit = parsed.get("semantic_citation_correct")

    if (
        not isinstance(facts_list, list)
        or not isinstance(unsupported, list)
        or not isinstance(supported, bool)
        or not isinstance(semantic_cit, bool)
    ):
        return {
            "judge_status": "malformed_output",
            "judge_error": "Judge JSON missing required fields or invalid field types.",
            "raw_judge_output": raw_text,
            "required_facts_assessment": [],
            "facts_covered_count": None,
            "facts_total_count": len(required_facts),
            "facts_coverage_rate": None,
            "unsupported_claims": [],
            "supported_by_supplied_evidence": None,
            "semantic_citation_correct": None,
            "notes": None,
        }

    covered_count = sum(
        1 for item in facts_list if isinstance(item, dict) and item.get("covered") is True
    )
    total_count = len(required_facts) if required_facts else len(facts_list)
    coverage_rate = covered_count / total_count if total_count > 0 else None

    return {
        "judge_status": "valid",
        "judge_error": None,
        "raw_judge_output": raw_text,
        "required_facts_assessment": facts_list,
        "facts_covered_count": covered_count,
        "facts_total_count": total_count,
        "facts_coverage_rate": coverage_rate,
        "unsupported_claims": [str(c) for c in unsupported if str(c).strip()],
        "supported_by_supplied_evidence": supported,
        "semantic_citation_correct": semantic_cit,
        "notes": parsed.get("notes"),
    }


class QAEvaluator:
    """
    Reproducible evaluation framework for Synapse's ResearchQA pipeline.
    """

    def __init__(self, qa_system=None, judge_llm=None, snapshot_chunks=None):
        self.qa_system = qa_system if qa_system is not None else ResearchQA()
        self.judge_llm = (
            judge_llm
            if judge_llm is not None
            else LLMService(options={"temperature": 0.0, "seed": 42})
        )
        self.snapshot_chunks = snapshot_chunks or {}

    def _build_judge_prompt(self, example, qa_result):
        citations = qa_result.get("citations", [])
        evidence_sections = []

        for cit in citations:
            cid = cit.get("chunk_id")
            snap = self.snapshot_chunks.get(cid)
            doc_text = snap["document"] if snap else "[Chunk text not in snapshot]"
            evidence_sections.append(
                f"[{cit.get('evidence_id', '?')}] (chunk_id={cid}, section={cit.get('section')}, page={cit.get('page')}):\n{doc_text}"
            )

        for ev in example.get("supporting_evidence", []):
            evidence_sections.append(
                f"[GOLD REF] (chunk_id={ev['chunk_id']}, section={ev['section']}, page={ev['page']}):\n{ev['quote']}"
            )

        facts_text = "\n".join(
            f"- {fact}" for fact in example.get("required_facts", [])
        )
        evidence_text = "\n\n".join(evidence_sections)

        return (
            f"QUESTION:\n{example['question']}\n\n"
            f"REQUIRED FACTS:\n{facts_text}\n\n"
            f"SUPPLIED EVIDENCE:\n{evidence_text}\n\n"
            f"GENERATED ANSWER:\n{qa_result.get('answer', '')}\n"
        )

    def evaluate_example(self, example):
        """Evaluate a single QA example and return a structured result dict."""
        ex_id = example["id"]
        question = example["question"]
        required_facts = example.get("required_facts", [])
        supporting_evidence = example.get("supporting_evidence", [])

        # 1. Run ResearchQA
        try:
            qa_result = self.qa_system.answer(question)
            generation_error = None
        except Exception as exc:
            qa_result = None
            generation_error = f"{type(exc).__name__}: {exc}"

        if generation_error is not None or qa_result is None:
            return {
                "id": ex_id,
                "question": question,
                "caveat": DATASET_CAVEATS.get(ex_id),
                "generation_error": generation_error,
                "abstained": False,
                "answer": None,
                "citations": [],
                "citation_errors": [],
                "snapshot_validation": validate_citations_against_snapshot(
                    [], self.snapshot_chunks
                ),
                "source_alignment": compute_source_alignment([], supporting_evidence),
                "provisional_llm_judge": {
                    "provisional": True,
                    "judge_model": getattr(self.judge_llm, "model", "unknown"),
                    "judge_status": "skipped_generation_error",
                    "judge_error": None,
                    "facts_covered_count": None,
                    "facts_total_count": len(required_facts),
                    "facts_coverage_rate": None,
                    "unsupported_claims": [],
                    "supported_by_supplied_evidence": None,
                    "semantic_citation_correct": None,
                },
            }

        citations = qa_result.get("citations", [])
        abstained = bool(qa_result.get("insufficient_evidence", False))
        citation_errors = qa_result.get("citation_errors", [])

        snapshot_validation = validate_citations_against_snapshot(
            citations, self.snapshot_chunks
        )
        source_alignment = compute_source_alignment(citations, supporting_evidence)

        # 2. Provisional LLM-as-judge (only if not abstained)
        if abstained:
            judge_result = {
                "provisional": True,
                "judge_model": getattr(self.judge_llm, "model", "unknown"),
                "judge_status": "skipped_abstention",
                "judge_error": None,
                "required_facts_assessment": [],
                "facts_covered_count": None,
                "facts_total_count": len(required_facts),
                "facts_coverage_rate": None,
                "unsupported_claims": [],
                "supported_by_supplied_evidence": None,
                "semantic_citation_correct": None,
                "notes": "Skipped judge because ResearchQA abstained.",
            }
        else:
            judge_prompt = self._build_judge_prompt(example, qa_result)
            try:
                raw_judge = self.judge_llm.generate(
                    JUDGE_SYSTEM_PROMPT,
                    judge_prompt,
                    options={"temperature": 0.0, "seed": 42},
                )
                parsed_judge = parse_judge_output(raw_judge, required_facts)
            except (LLMServiceError, Exception) as exc:
                parsed_judge = {
                    "judge_status": "judge_error",
                    "judge_error": f"{type(exc).__name__}: {exc}",
                    "raw_judge_output": None,
                    "required_facts_assessment": [],
                    "facts_covered_count": None,
                    "facts_total_count": len(required_facts),
                    "facts_coverage_rate": None,
                    "unsupported_claims": [],
                    "supported_by_supplied_evidence": None,
                    "semantic_citation_correct": None,
                    "notes": None,
                }
            judge_result = {
                "provisional": True,
                "judge_model": getattr(self.judge_llm, "model", "unknown"),
                **parsed_judge,
            }

        return {
            "id": ex_id,
            "question": question,
            "caveat": DATASET_CAVEATS.get(ex_id),
            "generation_error": None,
            "abstained": abstained,
            "answer": qa_result.get("answer"),
            "citations": citations,
            "citation_errors": citation_errors,
            "snapshot_validation": snapshot_validation,
            "source_alignment": source_alignment,
            "provisional_llm_judge": judge_result,
        }

    def evaluate_dataset(self, examples):
        """Evaluate a list of QA examples and compute aggregate metrics."""
        per_question = [self.evaluate_example(ex) for ex in examples]
        aggregate = compute_aggregate_metrics(per_question)
        return {
            "provisional_warning": (
                "Judge metrics are PROVISIONAL: produced by the same local model "
                "family (qwen2.5:3b) used for answer generation, not human ground truth. "
                "Source alignment measures chunk-ID overlap only, not semantic correctness."
            ),
            "aggregate_metrics": aggregate,
            "results": per_question,
        }


def compute_aggregate_metrics(per_question):
    """Aggregate per-question evaluation outcomes into summary metrics."""
    total = len(per_question)
    if total == 0:
        return {"total_examples": 0}

    gen_failures = sum(1 for r in per_question if r["generation_error"] is not None)
    completed = total - gen_failures
    abstentions = sum(1 for r in per_question if r["abstained"])
    with_citation_errors = sum(1 for r in per_question if r["citation_errors"])

    total_cited = sum(len(r["citations"]) for r in per_question)
    valid_snapshot_cited = sum(
        len(r["snapshot_validation"]["valid_snapshot_chunk_ids"])
        for r in per_question
    )
    snapshot_valid_rate = (
        valid_snapshot_cited / total_cited if total_cited > 0 else None
    )

    precisions = [
        r["source_alignment"]["source_precision"]
        for r in per_question
        if r["source_alignment"]["source_precision"] is not None
    ]
    recalls = [
        r["source_alignment"]["source_recall"]
        for r in per_question
        if r["source_alignment"]["source_recall"] is not None
    ]

    valid_judges = [
        r["provisional_llm_judge"]
        for r in per_question
        if r["provisional_llm_judge"]["judge_status"] == "valid"
    ]
    malformed_judges = sum(
        1
        for r in per_question
        if r["provisional_llm_judge"]["judge_status"] == "malformed_output"
    )
    error_judges = sum(
        1
        for r in per_question
        if r["provisional_llm_judge"]["judge_status"] == "judge_error"
    )

    fact_rates = [
        j["facts_coverage_rate"]
        for j in valid_judges
        if j["facts_coverage_rate"] is not None
    ]
    supported_flags = [
        1 if j["supported_by_supplied_evidence"] else 0 for j in valid_judges
    ]
    semantic_cit_flags = [
        1 if j["semantic_citation_correct"] else 0 for j in valid_judges
    ]
    unsupported_claim_count = sum(
        len(j["unsupported_claims"]) for j in valid_judges
    )

    return {
        "total_examples": total,
        "completed_generations": completed,
        "generation_failures": gen_failures,
        "abstention_count": abstentions,
        "abstention_rate": abstentions / total,
        "citation_error_count": with_citation_errors,
        "citation_error_rate": with_citation_errors / total,
        "total_citations_returned": total_cited,
        "snapshot_valid_citation_rate": snapshot_valid_rate,
        "mean_source_precision": (
            sum(precisions) / len(precisions) if precisions else None
        ),
        "mean_source_recall": sum(recalls) / len(recalls) if recalls else None,
        "provisional_judge_valid_count": len(valid_judges),
        "provisional_judge_malformed_count": malformed_judges,
        "provisional_judge_error_count": error_judges,
        "provisional_mean_fact_coverage_rate": (
            sum(fact_rates) / len(fact_rates) if fact_rates else None
        ),
        "provisional_supported_rate": (
            sum(supported_flags) / len(supported_flags) if supported_flags else None
        ),
        "provisional_semantic_citation_correct_rate": (
            sum(semantic_cit_flags) / len(semantic_cit_flags)
            if semantic_cit_flags
            else None
        ),
        "provisional_unsupported_claim_count": unsupported_claim_count,
    }


def save_evaluation_results(results, output_path):
    """Serialize evaluation results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return output_path
