"""
BGE Token Truncation Impact Audit for the 5 Provisionally Selected Benchmark Papers.
Read-only over app/, ChromaDB, and PDFs; writes debug/paper_preflight/token_truncation_audit.json.
"""
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
from app.ingestion.chunker import PaperChunker
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser
from app.retrieval.embeddings import EmbeddingService

SELECTED_IDS = ["2305.13062", "2402.02998", "2402.01149", "2212.10535", "2111.08647"]
META_CACHE = Path("debug/paper_preflight/arxiv_metadata.json")
OUT_JSON = Path("debug/paper_preflight/token_truncation_audit.json")


def strip_section_prefix(chunk_text: str, section_name: str) -> str:
    prefix = f"Section: {section_name}\n\n"
    return chunk_text[len(prefix):] if chunk_text.startswith(prefix) else chunk_text


def main():
    meta_by_id = json.loads(META_CACHE.read_text(encoding="utf-8"))
    emb_service = EmbeddingService()
    st_model = emb_service.model
    tok = st_model.tokenizer
    max_seq_len = int(st_model.max_seq_length)

    # Verify automatic truncation behavior on a >512-token dummy string
    dummy = "token " * 600
    tokenized_dummy = st_model.tokenize([dummy])
    actual_truncated_len = int(tokenized_dummy["input_ids"].shape[1])

    config_info = {
        "embedding_model": EMBEDDING_MODEL,
        "sentence_transformer_max_seq_length": max_seq_len,
        "tokenizer_model_max_length": int(tok.model_max_length),
        "verified_tokenize_output_len_on_600w": actual_truncated_len,
        "auto_truncates": actual_truncated_len == max_seq_len,
        "section_prefix_counts_toward_limit": True,
        "chunk_size_words": CHUNK_SIZE,
        "chunk_overlap_words": CHUNK_OVERLAP,
    }

    pdf_parser = PDFParser()
    sec_parser = SectionParser()
    chunker = PaperChunker()

    per_paper = {}
    agg = {
        "total_papers": len(SELECTED_IDS),
        "total_chunks": 0,
        "truncated_chunks": 0,
        "total_tokens": 0,
        "total_visible_tokens": 0,
        "total_excluded_tokens": 0,
        "recovery_counts": {"A_complete": 0, "B_partial": 0, "C_unrecovered": 0},
        "total_extracted_chars": 0,
        "total_chunk_stored_chars": 0,
        "total_embedding_visible_chars": 0,
    }

    for cid in SELECTED_IDS:
        m = meta_by_id[cid]
        pages = pdf_parser.parse(m["local_pdf_path"])
        sections = sec_parser.organize(pages)
        chunks = chunker.create_chunks(cid, sections)

        full_extracted_chars = sum(
            len(PaperChunker.clean_extraction_noise(s["content"], section_name=s["section"]).strip())
            for s in sections
            if s["content"].strip()
        )

        # Pass 1: tokenize every chunk and compute visible/truncated spans
        chunk_records = []
        for idx, c in enumerate(chunks):
            txt = c["text"]
            enc = tok(txt, return_offsets_mapping=True, add_special_tokens=True, truncation=False)
            n_tok = len(enc["input_ids"])
            vis_tok = min(n_tok, max_seq_len)
            exc_tok = max(0, n_tok - max_seq_len)
            exc_pct = round(100.0 * exc_tok / n_tok, 2) if n_tok else 0.0

            if exc_tok > 0:
                # Token index max_seq_len-2 is the last content token before [SEP]
                cut_char = enc["offset_mapping"][max_seq_len - 2][1]
            else:
                cut_char = len(txt)

            vis_text = txt[:cut_char]
            tail_text = txt[cut_char:]
            chunk_records.append({
                "global_idx": idx,
                "chunk_id": c["chunk_id"],
                "section": c["section"],
                "page": c["page"],
                "chunk_index": c["chunk_index"],
                "full_chars": len(txt),
                "visible_chars": len(vis_text),
                "total_tokens": n_tok,
                "visible_tokens": vis_tok,
                "excluded_tokens": exc_tok,
                "excluded_pct": exc_pct,
                "cut_char": cut_char,
                "visible_text": vis_text,
                "truncated_tail": tail_text,
                "visible_body": strip_section_prefix(vis_text, c["section"]),
            })

        # Pass 2: check overlap recovery in neighbouring chunk (same section & page, chunk_index + 1)
        rec_counts = Counter()
        affected_sections = Counter()
        tail_features = {"captions": 0, "equations": 0, "appendix": 0, "references": 0}

        for i, rec in enumerate(chunk_records):
            if rec["excluded_tokens"] == 0:
                rec["recovery_status"] = "not_truncated"
                continue

            affected_sections[rec["section"]] += 1
            tail = rec["truncated_tail"].strip()
            if re.search(r"\b(?:Figure|Table)\s+\d+[:.]", tail):
                tail_features["captions"] += 1
            if re.search(r"(?:=|\(\d+\)|∑|√|≤|≥|∈)", tail):
                tail_features["equations"] += 1
            if rec["section"] == "appendix":
                tail_features["appendix"] += 1
            if rec["section"] == "references":
                tail_features["references"] += 1

            # Check if next chunk in list belongs to the SAME (section, page) block
            nxt = chunk_records[i + 1] if i + 1 < len(chunk_records) else None
            same_block = (
                nxt is not None
                and nxt["section"] == rec["section"]
                and nxt["page"] == rec["page"]
                and nxt["chunk_index"] == rec["chunk_index"] + 1
            )

            if not same_block or not tail:
                rec["recovery_status"] = "C_unrecovered"
                rec["recovery_reason"] = "final_chunk_in_section_page_block"
                rec_counts["C_unrecovered"] += 1
            else:
                nxt_vis_body = nxt["visible_body"]
                tail_words = tail.split()
                nxt_vis_words = nxt_vis_body.split()
                # Exact substring match in next chunk's embedding-visible body
                if tail in nxt_vis_body:
                    rec["recovery_status"] = "A_complete"
                    rec["recovery_reason"] = "exact_tail_in_next_visible_prefix"
                    rec_counts["A_complete"] += 1
                else:
                    # Check word overlap (how many tail words appear in next visible body)
                    # Note: tail[0] might be a split word if cut_char split mid-token, so compare words[1:] or full
                    matched_words = sum(1 for w in tail_words if w in nxt_vis_words)
                    if matched_words > 0:
                        rec["recovery_status"] = "B_partial"
                        rec["recovery_reason"] = f"partial_overlap_{matched_words}_of_{len(tail_words)}_words"
                        rec_counts["B_partial"] += 1
                    else:
                        rec["recovery_status"] = "C_unrecovered"
                        rec["recovery_reason"] = "tail_outside_next_visible_prefix"
                        rec_counts["C_unrecovered"] += 1

        exc_list = [r["excluded_tokens"] for r in chunk_records if r["excluded_tokens"] > 0]
        p_summary = {
            "id_with_version": m["id_with_version"],
            "title": m["title"],
            "total_chunks": len(chunk_records),
            "chunks_exceeding_512": len(exc_list),
            "total_tokens": sum(r["total_tokens"] for r in chunk_records),
            "total_visible_tokens": sum(r["visible_tokens"] for r in chunk_records),
            "total_excluded_tokens": sum(exc_list),
            "avg_excluded_tokens_affected": round(sum(exc_list) / len(exc_list), 2) if exc_list else 0.0,
            "max_excluded_tokens": max(exc_list) if exc_list else 0,
            "recovery_counts": {
                "A_complete": rec_counts["A_complete"],
                "B_partial": rec_counts["B_partial"],
                "C_unrecovered": rec_counts["C_unrecovered"],
            },
            "affected_sections": dict(affected_sections),
            "tail_content_flags": tail_features,
            "full_extracted_chars": full_extracted_chars,
            "full_chunk_stored_chars": sum(r["full_chars"] for r in chunk_records),
            "embedding_visible_chars": sum(r["visible_chars"] for r in chunk_records),
        }

        per_paper[cid] = {
            "summary": p_summary,
            # Store compact per-chunk metrics (plus full_text/visible_text lengths & tail preview)
            "chunks": [
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("visible_text", "visible_body")
                }
                for r in chunk_records
            ],
        }

        agg["total_chunks"] += p_summary["total_chunks"]
        agg["truncated_chunks"] += p_summary["chunks_exceeding_512"]
        agg["total_tokens"] += p_summary["total_tokens"]
        agg["total_visible_tokens"] += p_summary["total_visible_tokens"]
        agg["total_excluded_tokens"] += p_summary["total_excluded_tokens"]
        for k in ("A_complete", "B_partial", "C_unrecovered"):
            agg["recovery_counts"][k] += p_summary["recovery_counts"][k]
        agg["total_extracted_chars"] += full_extracted_chars
        agg["total_chunk_stored_chars"] += p_summary["full_chunk_stored_chars"]
        agg["total_embedding_visible_chars"] += p_summary["embedding_visible_chars"]

        print(
            f"{m['id_with_version']}: chunks={p_summary['total_chunks']}, trunc={p_summary['chunks_exceeding_512']}, "
            f"exc_tok={p_summary['total_excluded_tokens']}, rec={p_summary['recovery_counts']}"
        )

    agg["visible_token_coverage_pct"] = round(100.0 * agg["total_visible_tokens"] / agg["total_tokens"], 2)
    agg["visible_char_coverage_pct"] = round(100.0 * agg["total_embedding_visible_chars"] / agg["total_chunk_stored_chars"], 2)

    out = {
        "embedding_config": config_info,
        "aggregate": agg,
        "papers": per_paper,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("AGGREGATE:", agg)


if __name__ == "__main__":
    main()
