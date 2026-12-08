"""
Extractive Evidence Selection Experiment (debug/test_extractive_selection.py).
Tests whether qwen2.5:3b can select the smallest set of pre-segmented sentence
unit IDs (e.g. E1.S3) for qa_01 without generating or paraphrasing claims.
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
from debug.test_sentence_evidence_generation import (
    reconstruct_from_units,
    segment_passage_exact,
)


class ExtractiveSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_evidence_units: list[str]


EXTRACTIVE_SYSTEM_PROMPT = """You are a precise evidence-selection assistant.
Given a research question and pre-segmented sentence units (e.g. E1.S1, E1.S2), select ONLY the smallest set of unit IDs whose sentences directly answer the question.

Rules:
1. Return JSON matching {"selected_evidence_units": ["E1.S3", ...]}.
2. Select ONLY existing unit IDs from the provided list.
3. Prefer the minimal set of sentences needed to completely answer all parts of the question.
4. Do NOT select Section headers, off-topic sentences, or redundant background sentences.
5. If no units answer the question, return {"selected_evidence_units": []}.
"""


def main():
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        dataset = json.load(f)
    qa_01 = next(ex for ex in dataset if ex["id"] == "qa_01")
    question = qa_01["question"]

    print(f"Question ({qa_01['id']}): {question}\n")

    retriever = PaperRetriever()
    passages = retriever.retrieve(question, top_k=5)

    unit_map = {}
    prompt_blocks = []

    for p_idx, p in enumerate(passages, start=1):
        eid = f"E{p_idx}"
        meta = p["metadata"]
        cid = p.get("chunk_id")
        raw_text = p["text"]

        units, trailing = segment_passage_exact(raw_text)
        assert reconstruct_from_units(units, trailing) == raw_text

        block_lines = [
            f"[{eid}] (Paper: {meta['paper_id']} | Section: {meta['section']} | Page: {meta['page']})"
        ]
        for u_idx, u in enumerate(units, start=1):
            uid = f"{eid}.S{u_idx}"
            unit_map[uid] = {
                "text": u["text"],
                "chunk_id": cid,
                "paper_id": meta["paper_id"],
                "section": meta["section"],
                "page": meta["page"],
            }
            block_lines.append(f"  {uid}: {u['text']}")
        prompt_blocks.append("\n".join(block_lines))

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"AVAILABLE EVIDENCE UNITS:\n" + "\n\n".join(prompt_blocks) + "\n\n"
        "Select the smallest set of unit IDs that directly answers the question."
    )

    client = ollama.Client(timeout=180.0)
    response = client.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": EXTRACTIVE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format=ExtractiveSelection.model_json_schema(),
        options=dict(LLMService.DEFAULT_OPTIONS),
        keep_alive="5m",
        stream=False,
    )

    raw_content = response.message.content
    print("=== RAW OLLAMA RESPONSE ===")
    print(raw_content)

    try:
        parsed = ExtractiveSelection.model_validate_json(raw_content)
        pydantic_status = "VALID"
    except ValidationError as exc:
        print(f"\n=== PYDANTIC VALIDATION FAILED ===\n{exc}")
        return

    print(f"\n=== PYDANTIC VALIDATION: {pydantic_status} ===")

    valid_ids = []
    unknown_ids = []
    seen = set()
    for uid in parsed.selected_evidence_units:
        if uid not in unit_map:
            unknown_ids.append(uid)
        elif uid not in seen:
            seen.add(uid)
            valid_ids.append(uid)

    resolved_units = [{"unit_id": uid, **unit_map[uid]} for uid in valid_ids]

    # Construct extractive answer in Python without LLM rewriting
    extractive_lines = []
    citations = []
    for ru in resolved_units:
        extractive_lines.append(
            f"- [{ru['unit_id']}] {ru['text']} "
            f"({ru['paper_id']} | {ru['section']} | p.{ru['page']})"
        )
        citations.append({
            "unit_id": ru["unit_id"],
            "chunk_id": ru["chunk_id"],
            "paper_id": ru["paper_id"],
            "section": ru["section"],
            "page": ru["page"],
        })

    extractive_answer = "\n".join(extractive_lines)

    # Chunk-level source alignment against qa_01 supporting_evidence
    expected_chunks = {ev["chunk_id"] for ev in qa_01["supporting_evidence"]}
    selected_chunks = {ru["chunk_id"] for ru in resolved_units}
    aligned_units = [ru["unit_id"] for ru in resolved_units if ru["chunk_id"] in expected_chunks]
    chunk_precision = len(aligned_units) / len(resolved_units) if resolved_units else 0.0
    chunk_recall = len(selected_chunks & expected_chunks) / len(expected_chunks) if expected_chunks else 0.0

    print("\n=== VALIDATION SUMMARY ===")
    print(f"  selected_evidence_units (raw): {parsed.selected_evidence_units}")
    print(f"  valid_unique_ids:              {valid_ids}")
    print(f"  unknown_ids:                   {unknown_ids}")
    print(f"  chunk_source_precision:        {chunk_precision:.3f} ({len(aligned_units)}/{len(resolved_units)} units from gold chunk)")
    print(f"  chunk_source_recall:           {chunk_recall:.3f} ({len(selected_chunks & expected_chunks)}/{len(expected_chunks)} gold chunks)")

    print("\n=== EXTRACTIVE ANSWER (CONSTRUCTED BY PYTHON) ===")
    print(extractive_answer)

    out_path = "debug/extractive_selection_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "question_id": qa_01["id"],
                "question": question,
                "pydantic_status": pydantic_status,
                "raw_response": raw_content,
                "valid_selected_ids": valid_ids,
                "unknown_ids": unknown_ids,
                "extractive_answer": extractive_answer,
                "citations": citations,
                "resolved_units": resolved_units,
                "chunk_source_precision": chunk_precision,
                "chunk_source_recall": chunk_recall,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved result to {out_path}")


if __name__ == "__main__":
    main()
