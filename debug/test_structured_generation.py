"""
Evidence-Quote Structured Generation Prototype (debug/test_structured_generation.py).
Uses ollama==0.6.3 JSON schema structured outputs with qwen2.5:3b on qa_01.
Each claim requires at least one {evidence_id, quote} item verified as an exact
substring of the referenced passage.
"""
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ollama
from pydantic import BaseModel, ConfigDict, ValidationError

from app.generation.llm import LLMService
from app.retrieval.retriever import PaperRetriever


class SupportingEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    quote: str


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    supporting_evidence: list[SupportingEvidence]


class StructuredAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim]


STRUCTURED_QUOTE_SYSTEM_PROMPT = """You are a strict research paper assistant.
Answer the question using ONLY the provided evidence passages [E1]..[E5].

Rules:
1. Return a JSON object with a top-level "claims" array.
2. Each claim object must have:
   - "text": a concise, accurate factual statement answering the question
   - "supporting_evidence": a non-empty array of {"evidence_id": "E1", "quote": "..."} objects
3. Every "quote" MUST be an exact, verbatim substring copied character-for-character from the Evidence text of the referenced "evidence_id" (do not paraphrase or alter punctuation/spacing inside "quote").
4. Only include claims directly relevant to the question. Avoid unrelated details (such as positional encoding) unless directly relevant to the question.
5. Be precise about architecture details:
   - Describe both the encoder's two sub-layers and the decoder's three sub-layers accurately.
   - Attribute masking specifically to the decoder's self-attention sub-layer, NOT the encoder-decoder attention sub-layer.
   - Include residual connections/layer normalization and hidden dimension dmodel = 512 if present in the evidence.
6. Never invent facts or use external knowledge.
"""


def main():
    # 1. Load qa_01 and Condition B snapshot
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        dataset = json.load(f)
    qa_01 = next(ex for ex in dataset if ex["id"] == "qa_01")

    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    question = qa_01["question"]
    print(f"Question ({qa_01['id']}): {question}\n")

    # 2. Retrieve the same 5 passages as ResearchQA
    retriever = PaperRetriever()
    passages = retriever.retrieve(question, top_k=5)

    evidence_blocks = []
    evidence_map = {}

    print("=== RETRIEVED PASSAGES (top_k=5) ===")
    for idx, p in enumerate(passages, start=1):
        eid = f"E{idx}"
        meta = p["metadata"]
        cid = p.get("chunk_id")
        in_snap = cid in snapshot
        evidence_map[eid] = {"chunk_id": cid, "metadata": meta, "text": p["text"]}
        print(
            f"  [{eid}] chunk_id={cid}, section={meta['section']}, "
            f"page={meta['page']}, dist={p['distance']:.4f}, in_snapshot={in_snap}"
        )
        evidence_blocks.append(
            f"[{eid}]\n"
            f"Paper ID: {meta['paper_id']}\n"
            f"Section: {meta['section']}\n"
            f"Page: {meta['page']}\n"
            f"Evidence:\n{p['text']}\n\n"
        )

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"AVAILABLE EVIDENCE:\n{''.join(evidence_blocks)}"
        "Return JSON matching the schema. Every quote must be an exact verbatim substring."
    )

    schema = StructuredAnswer.model_json_schema()

    # 3. Single live Ollama generation
    client = ollama.Client(timeout=180.0)
    response = client.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": STRUCTURED_QUOTE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format=schema,
        options={**LLMService.DEFAULT_OPTIONS, "num_predict": 1024},
        keep_alive="5m",
        stream=False,
    )

    raw_content = response.message.content
    print("\n=== RAW OLLAMA RESPONSE ===")
    print(raw_content)

    # 4. Pydantic validation
    try:
        parsed = StructuredAnswer.model_validate_json(raw_content)
        pydantic_status = "VALID"
    except ValidationError as exc:
        print(f"\n=== PYDANTIC VALIDATION FAILED ===\n{exc}")
        return

    print(f"\n=== PYDANTIC VALIDATION: {pydantic_status} ===")

    # 5. Programmatic evidence & exact quote verification
    validation_errors = []
    claim_results = []

    if not parsed.claims:
        validation_errors.append("Top-level 'claims' array is empty.")

    for c_idx, claim in enumerate(parsed.claims, start=1):
        claim_errors = []
        if not claim.text.strip():
            claim_errors.append(f"Claim {c_idx}: empty text.")
        if not claim.supporting_evidence:
            claim_errors.append(f"Claim {c_idx}: empty supporting_evidence.")

        ev_checks = []
        for e_idx, ev in enumerate(claim.supporting_evidence, start=1):
            eid = ev.evidence_id
            quote = ev.quote
            if eid not in evidence_map:
                err = f"Claim {c_idx} evidence {e_idx}: unknown evidence_id '{eid}'."
                claim_errors.append(err)
                ev_checks.append({
                    "evidence_id": eid,
                    "chunk_id": None,
                    "id_valid": False,
                    "quote_exact_match": False,
                    "quote": quote,
                })
                continue

            passage_text = evidence_map[eid]["text"]
            is_nonempty = bool(quote.strip())
            exact_match = is_nonempty and (quote in passage_text)
            if not exact_match:
                err = (
                    f"Claim {c_idx} evidence {e_idx} ({eid}): "
                    f"quote is NOT an exact substring of referenced passage."
                )
                claim_errors.append(err)

            ev_checks.append({
                "evidence_id": eid,
                "chunk_id": evidence_map[eid]["chunk_id"],
                "id_valid": True,
                "quote_exact_match": exact_match,
                "quote": quote,
            })

        validation_errors.extend(claim_errors)
        claim_passed = len(claim_errors) == 0
        claim_results.append({
            "claim_index": c_idx,
            "text": claim.text,
            "passed": claim_passed,
            "errors": claim_errors,
            "supporting_evidence": ev_checks,
        })

        print(f"\n  Claim {c_idx} [{'PASS' if claim_passed else 'FAIL'}]: {claim.text}")
        for ec in ev_checks:
            print(
                f"    - [{ec['evidence_id']} -> {ec['chunk_id']}] "
                f"id_valid={ec['id_valid']}, exact_match={ec['quote_exact_match']}"
            )
            print(f"      quote: {ec['quote']!r}")
        if claim_errors:
            print(f"    errors: {claim_errors}")

    print("\n=== SUMMARY VALIDATION ERRORS ===")
    print(validation_errors if validation_errors else "None (all claims & quotes verified)")

    # Save debug artifact
    out_path = "debug/structured_generation_quote_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "question_id": qa_01["id"],
                "question": question,
                "pydantic_status": pydantic_status,
                "raw_response": raw_content,
                "validation_errors": validation_errors,
                "claims": claim_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved debug output to {out_path}")


if __name__ == "__main__":
    main()
