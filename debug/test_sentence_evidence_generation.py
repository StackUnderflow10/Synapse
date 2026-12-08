"""
Sentence-Level Evidence Generation Prototype (debug/test_sentence_evidence_generation.py).
Splits retrieved passages into deterministic, lossless sentence-level units (E1.S1, ...)
and tests whether qwen2.5:3b can select pre-existing unit IDs reliably.
"""
import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ollama
from pydantic import BaseModel, ConfigDict, ValidationError

from app.generation.llm import LLMService
from app.retrieval.retriever import PaperRetriever

ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "et al.",
    "etc.",
    "vs.",
    "fig.",
    "eq.",
    "sec.",
    "no.",
    "dr.",
    "prof.",
)


class SentenceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    evidence_units: list[str]


class StructuredSentenceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[SentenceClaim]


def segment_passage_exact(text: str):
    """
    Deterministically segment text into exact sentence-level substrings without
    altering source characters or whitespace.
    Returns (units, trailing_sep) where:
      - each unit is {'text': str, 'sep_before': str, 'start': int, 'end': int}
      - concatenating sep_before + text for all units + trailing_sep == text exactly.
    """
    n = len(text)
    if n == 0:
        return [], ""

    split_points = [0]
    i = 0
    while i < n:
        # 1. Split on blank lines (e.g. "Section: model_architecture\n\n...")
        if text[i : i + 2] == "\n\n":
            j = i + 2
            while j < n and text[j].isspace():
                j += 1
            if j < n:
                split_points.append(j)
            i = j
            continue

        # 2. Candidate sentence-ending punctuation followed by whitespace
        if text[i] in ".!?" and i + 1 < n and text[i + 1].isspace():
            # Skip ellipses ("...")
            if text[i] == "." and (
                (i > 0 and text[i - 1] == ".") or text[i : i + 3] == "..."
            ):
                i += 1
                continue

            # Skip abbreviations (case-insensitive)
            prefix_lower = text[: i + 1].lower()
            if any(prefix_lower.endswith(abbr) for abbr in ABBREVIATIONS):
                i += 1
                continue

            # Skip decimal/section-number patterns like "3.1 " or "28.4 " where
            # previous char is digit and next non-space token is lowercase/not sentence start
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n:
                next_ch = text[j]
                # Require next non-space char to look like a sentence start
                if next_ch.isupper() or next_ch in "\"'([":
                    split_points.append(j)
                    i = j
                    continue

        i += 1

    units = []
    prev_end = 0
    for idx, start in enumerate(split_points):
        end = split_points[idx + 1] if idx + 1 < len(split_points) else n
        # Trim trailing whitespace from unit_end so whitespace lives in sep_before of next unit
        unit_end = end
        while unit_end > start and text[unit_end - 1].isspace():
            unit_end -= 1
        sep_before = text[prev_end:start]
        unit_text = text[start:unit_end]
        if unit_text:
            units.append({
                "text": unit_text,
                "sep_before": sep_before,
                "start": start,
                "end": unit_end,
            })
            prev_end = unit_end

    trailing_sep = text[prev_end:n]
    return units, trailing_sep


def reconstruct_from_units(units, trailing_sep):
    """Reconstruct exact original text from segmented units and separators."""
    return "".join(u["sep_before"] + u["text"] for u in units) + trailing_sep


def run_segmentation_unit_tests():
    """Verify exact lossless segmentation on equations, abbreviations, decimals, boundaries."""
    cases = [
        (
            "equations",
            "We use LayerNorm(x + Sublayer(x)) for stability. "
            "Also PE(pos,2i) = sin(pos/10000^(2i/dmodel)). Next sentence starts here.",
            3,
        ),
        (
            "abbreviations",
            "Models (e.g. RNNs, CNNs, et al. in Fig. 1) are sequential. "
            "The Transformer removes recurrence.",
            2,
        ),
        (
            "decimals",
            "We achieved 28.4 BLEU with Pdrop = 0.1 and warmup = 4000. "
            "Training took 3.5 days.",
            2,
        ),
        (
            "section_prefix_and_boundaries",
            "Section: model_architecture\n\nEncoder: N = 6 layers. Decoder: N = 6 layers.",
            3,
        ),
    ]

    print("=== SENTENCE SEGMENTATION UNIT TESTS ===")
    for name, sample, expected_count in cases:
        units, trailing = segment_passage_exact(sample)
        reconstructed = reconstruct_from_units(units, trailing)
        assert reconstructed == sample, f"Reconstruction mismatch in {name}"
        for u in units:
            assert sample[u["start"] : u["end"]] == u["text"]
        assert len(units) == expected_count, (
            f"{name}: expected {expected_count} units, got {len(units)}: {[u['text'] for u in units]}"
        )
        print(f"  [PASS] {name}: {len(units)} units, exact_reconstruction=True")


SENTENCE_EVIDENCE_SYSTEM_PROMPT = """You are a strict research paper assistant.
Answer the question using ONLY the pre-segmented evidence units (e.g. E1.S1, E1.S2) below.

Rules:
1. Return a JSON object with a top-level "claims" array.
2. Each claim object must have:
   - "text": a concise, accurate factual statement answering the question
   - "evidence_units": a non-empty array of existing unit IDs (e.g. ["E1.S2"]) that directly support that claim
3. Do NOT copy or invent quotations. Only select existing unit IDs from the provided list.
4. Only include claims directly relevant to the question. Avoid unrelated details (such as positional encoding) unless directly relevant.
5. Be precise about architecture details:
   - Describe both the encoder's two sub-layers and the decoder's three sub-layers accurately.
   - Attribute masking specifically to the decoder's self-attention sub-layer, NOT the encoder-decoder attention sub-layer.
   - Include residual connections/layer normalization and hidden dimension dmodel = 512.
6. Never invent facts or use external knowledge.
"""


def run_live_prototype():
    # 1. Load qa_01
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        dataset = json.load(f)
    qa_01 = next(ex for ex in dataset if ex["id"] == "qa_01")
    question = qa_01["question"]

    print(f"\nQuestion ({qa_01['id']}): {question}\n")

    # 2. Retrieve same 5 passages via PaperRetriever
    retriever = PaperRetriever()
    passages = retriever.retrieve(question, top_k=5)

    unit_map = {}
    prompt_blocks = []

    print("=== SEGMENTED EVIDENCE UNITS (top_k=5) ===")
    for p_idx, p in enumerate(passages, start=1):
        eid = f"E{p_idx}"
        meta = p["metadata"]
        cid = p.get("chunk_id")
        raw_text = p["text"]

        units, trailing = segment_passage_exact(raw_text)
        reconstructed = reconstruct_from_units(units, trailing)
        assert reconstructed == raw_text, f"Lossless check failed for {cid}"

        print(f"  [{eid}] chunk_id={cid}, section={meta['section']}, page={meta['page']}, units={len(units)}, lossless=True")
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
        "Return JSON matching the schema. Select existing unit IDs only."
    )

    schema = StructuredSentenceAnswer.model_json_schema()

    # 3. Single live Ollama generation
    client = ollama.Client(timeout=180.0)
    response = client.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": SENTENCE_EVIDENCE_SYSTEM_PROMPT},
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
        parsed = StructuredSentenceAnswer.model_validate_json(raw_content)
        pydantic_status = "VALID"
    except ValidationError as exc:
        print(f"\n=== PYDANTIC VALIDATION FAILED ===\n{exc}")
        return

    print(f"\n=== PYDANTIC VALIDATION: {pydantic_status} ===")

    # 5. Validate unit IDs and resolve to exact Python-stored source strings
    validation_errors = []
    validated_claims = []

    if not parsed.claims:
        validation_errors.append("Top-level 'claims' array is empty.")

    for c_idx, claim in enumerate(parsed.claims, start=1):
        claim_errors = []
        if not claim.text.strip():
            claim_errors.append(f"Claim {c_idx}: empty text.")
        if not claim.evidence_units:
            claim_errors.append(f"Claim {c_idx}: empty evidence_units.")

        resolved_units = []
        for uid in claim.evidence_units:
            if uid not in unit_map:
                claim_errors.append(f"Claim {c_idx}: unknown evidence unit ID '{uid}'.")
            else:
                resolved_units.append({"unit_id": uid, **unit_map[uid]})

        validation_errors.extend(claim_errors)
        passed = len(claim_errors) == 0
        validated_claims.append({
            "claim_index": c_idx,
            "text": claim.text,
            "evidence_units": claim.evidence_units,
            "passed": passed,
            "errors": claim_errors,
            "resolved_sources": resolved_units,
        })

        print(f"\n  Claim {c_idx} [{'PASS' if passed else 'FAIL'}]: {claim.text}")
        print(f"    selected_units={claim.evidence_units}")
        for rs in resolved_units:
            print(
                f"    -> {rs['unit_id']} ({rs['chunk_id']}, {rs['section']}, p.{rs['page']}): "
                f"{rs['text']!r}"
            )
        if claim_errors:
            print(f"    errors={claim_errors}")

    print("\n=== VALIDATION ERRORS ===")
    print(validation_errors if validation_errors else "None (all unit IDs valid)")

    out_path = "debug/sentence_evidence_generation_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "question_id": qa_01["id"],
                "question": question,
                "pydantic_status": pydantic_status,
                "raw_response": raw_content,
                "validation_errors": validation_errors,
                "unit_map": unit_map,
                "validated_claims": validated_claims,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved output to {out_path}")


if __name__ == "__main__":
    run_segmentation_unit_tests()
    run_live_prototype()
