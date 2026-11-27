"""
Comprehensive Audit Script for Synapse Retrieval Pipeline (Phases 1-4)
"""
import os
import sys

# Set offline mode BEFORE any imports
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import CHROMA_DIR, PAPERS_DIR, EMBEDDING_MODEL
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser
from app.ingestion.chunker import PaperChunker
from sentence_transformers import SentenceTransformer
import chromadb

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def compute_metrics(ranks):
    r1, r5, r10, mrr = 0, 0, 0, 0.0
    n = len(ranks)
    for r in ranks:
        if r is not None:
            if r <= 1: r1 += 1
            if r <= 5: r5 += 1
            if r <= 10: r10 += 1
            mrr += 1.0 / r
    return {"recall@1": r1 / n, "recall@5": r5 / n, "recall@10": r10 / n, "MRR": mrr / n}

def rank_dense_scores(q_emb, doc_embeddings, exclude_indices=None):
    scores = []
    for i, emb in enumerate(doc_embeddings):
        if exclude_indices and i in exclude_indices:
            continue
        sim = cosine_sim(q_emb, emb)
        scores.append((i, sim))
    scores.sort(key=lambda x: -x[1])
    return scores

def find_gold(ranked_indices, texts, gold_substring):
    gold_lower = gold_substring.lower()
    variants = [gold_lower]
    if "√" in gold_lower or "sqrt" in gold_lower:
        variants.extend(["sqrt", "scale the dot products", "1/√", "scaling factor"])
    for rank_idx, doc_idx in enumerate(ranked_indices):
        doc_lower = texts[doc_idx].lower()
        for v in variants:
            if v in doc_lower:
                return rank_idx + 1, doc_idx
    return None, None

def main():
    print("=" * 80, flush=True)
    print("PHASE 1: TRACING COMPLETE DATA FLOW", flush=True)
    print("=" * 80, flush=True)

    # 1. Inspect PDF Extraction and Current Ingestion
    pdf_path = PAPERS_DIR / "1706.03762.pdf"
    parser = PDFParser()
    pages = parser.parse(str(pdf_path))
    sp = SectionParser()
    sections = sp.organize(pages)
    chunker = PaperChunker()
    regen_chunks = chunker.create_chunks("1706.03762", sections)

    print(f"PDF Pages parsed: {len(pages)}", flush=True)
    print(f"Sections detected: {len(sections)}", flush=True)
    print(f"Chunks produced by current PaperChunker: {len(regen_chunks)}", flush=True)

    # Check whether regenerated chunks have contextualized text
    regen_has_section_prefix = [c["text"].startswith(f"Section: {c['section']}\n\n") for c in regen_chunks]
    print(f"Regenerated chunks containing 'Section: <heading>\\n\\n': {sum(regen_has_section_prefix)}/{len(regen_chunks)}", flush=True)

    # 2. Inspect stored_chunks.json
    stored_path = os.path.join(os.path.dirname(__file__), "stored_chunks.json")
    with open(stored_path, encoding="utf-8") as f:
        stored_chunks = json.load(f)
    print(f"\nstored_chunks.json records: {len(stored_chunks)}", flush=True)
    stored_has_prefix = [s["document"].startswith(f"Section: {s['metadata']['section']}\n\n") for s in stored_chunks]
    print(f"stored_chunks containing 'Section: <heading>\\n\\n': {sum(stored_has_prefix)}/{len(stored_chunks)}", flush=True)

    # 3. Inspect ChromaDB
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection("research_papers")
    chroma_count = col.count()
    chroma_all = col.get(include=["documents", "metadatas", "embeddings"])
    print(f"\nChromaDB collection count: {chroma_count}", flush=True)
    chroma_has_prefix = [d.startswith(f"Section: {m['section']}\n\n") for d, m in zip(chroma_all["documents"], chroma_all["metadatas"])]
    print(f"ChromaDB documents containing 'Section: <heading>\\n\\n': {sum(chroma_has_prefix)}/{chroma_count}", flush=True)

    # Compare regen vs stored vs ChromaDB
    print("\n--- Comparing Regenerated vs stored_chunks.json vs ChromaDB ---", flush=True)
    stored_ids = [s["id"] for s in stored_chunks]
    regen_ids = [c["chunk_id"] for c in regen_chunks]
    chroma_ids = chroma_all["ids"]

    print(f"IDs match (regen == stored): {regen_ids == stored_ids}", flush=True)
    print(f"IDs match (stored == chroma): {stored_ids == chroma_ids}", flush=True)

    # Check text match between regen and stored
    text_mismatches = sum(r["text"] != s["document"] for r, s in zip(regen_chunks, stored_chunks))
    print(f"Text mismatches between current regen and stored_chunks.json: {text_mismatches}", flush=True)

    # Check text match between stored and chroma
    chroma_id_map = {cid: idx for idx, cid in enumerate(chroma_ids)}
    chroma_text_mismatches = sum(s["document"] != chroma_all["documents"][chroma_id_map[s["id"]]] for s in stored_chunks)
    print(f"Text mismatches between stored_chunks.json and ChromaDB: {chroma_text_mismatches}", flush=True)

    # Check metadata match
    sec_mismatches = sum(r["section"] != s["metadata"]["section"] for r, s in zip(regen_chunks, stored_chunks))
    print(f"Section metadata mismatches: {sec_mismatches}", flush=True)

    # 4. Check Original vs Contextualized text separation
    print("\n--- Checking Original vs Contextualized Text ---", flush=True)
    contextualized_texts = [s["document"] for s in stored_chunks]
    original_texts = []
    for s in stored_chunks:
        pref = f"Section: {s['metadata']['section']}\n\n"
        doc = s["document"]
        if doc.startswith(pref):
            doc = doc[len(pref):]
        original_texts.append(doc)

    print(f"Sample Chunk 0 (Original):\n{repr(original_texts[0][:100])}", flush=True)
    print(f"Sample Chunk 0 (Contextualized):\n{repr(contextualized_texts[0][:120])}", flush=True)

    # 5. Embeddings check
    print("\n--- Checking Embeddings ---", flush=True)
    model = SentenceTransformer(EMBEDDING_MODEL)

    orig_embs = model.encode(original_texts, normalize_embeddings=True)
    cont_embs = model.encode(contextualized_texts, normalize_embeddings=True)
    chroma_embs = np.array([chroma_all["embeddings"][chroma_id_map[s["id"]]] for s in stored_chunks])

    diff_chroma_cont = np.max(np.abs(chroma_embs - cont_embs))
    print(f"Max abs diff between ChromaDB embeddings and Contextualized embeddings: {diff_chroma_cont:.8f}", flush=True)

    diff_chroma_orig = np.max(np.abs(chroma_embs - orig_embs))
    print(f"Max abs diff between ChromaDB embeddings and Original embeddings: {diff_chroma_orig:.8f}", flush=True)

    cos_sims = [cosine_sim(orig_embs[i], cont_embs[i]) for i in range(len(stored_chunks))]
    print(f"Cosine similarity between Original and Contextualized chunk embeddings: min={min(cos_sims):.4f}, mean={np.mean(cos_sims):.4f}, max={max(cos_sims):.4f}", flush=True)

    # 6. Evaluation pipeline audit: does task89_evaluation.py query ChromaDB?
    print("\n--- Evaluation Script (debug/task89_evaluation.py) Audit ---", flush=True)
    print("Q: Does task89_evaluation.py use ChromaDB collection?")
    print("A: NO. It loads debug/stored_chunks.json and re-encodes documents in-memory.")
    print("Q: What document embeddings did task89_evaluation.py use for rank_dense in experiments?")
    print("A: Line 242 passes doc_embeddings=contextualized_embeddings to rank_dense for all experiments.")
    print("Q: What happened to the A/B section-context experiment inside task89_evaluation.py?")
    print("A: Lines 306-307 have a bug: `ranks_b = ab_results['B_section_context']['gold_ranks']` is inside the loop before key 'B_section_context' is created!")

    # =========================================================================
    print("\n" + "=" * 80, flush=True)
    print("PHASE 2 & 3: GOLD SUBSTRING & EVALUATION CORRECTNESS AUDIT", flush=True)
    print("=" * 80, flush=True)

    with open(os.path.join(os.path.dirname(__file__), "gold_queries.json"), encoding="utf-8") as f:
        gold_queries = json.load(f)

    print(f"Loaded {len(gold_queries)} gold queries.\n", flush=True)

    for q_idx, gq in enumerate(gold_queries, 1):
        q = gq["query"]
        sub = gq["gold_substring"]
        sub_lower = sub.lower()
        variants = [sub_lower]
        if "√" in sub_lower or "sqrt" in sub_lower:
            variants.extend(["sqrt", "scale the dot products", "1/√", "scaling factor"])

        matching_chunks = []
        for i, doc in enumerate(original_texts):
            doc_lower = doc.lower()
            if any(v in doc_lower for v in variants):
                s = stored_chunks[i]
                matching_chunks.append((s["id"], s["metadata"]["section"], s["metadata"]["page"], doc[:100].replace("\n", " ")))

        print(f"Query {q_idx}: \"{q}\"", flush=True)
        print(f"  Gold substring: \"{sub}\"", flush=True)
        print(f"  Matching chunks count: {len(matching_chunks)}", flush=True)
        for mc in matching_chunks:
            print(f"    - {mc[0]} (sec={mc[1]}, p={mc[2]}): {mc[3]}...", flush=True)
        if len(matching_chunks) == 0:
            print("    [WARNING] NO CHUNKS MATCH THIS SUBSTRING!", flush=True)
        elif len(matching_chunks) > 1:
            print(f"    [NOTE] MULTIPLE MATCHES! Check if matches are false positives.", flush=True)
        print()

    # =========================================================================
    print("=" * 80, flush=True)
    print("PHASE 4: ISOLATED A/B SECTION-CONTEXT EXPERIMENT", flush=True)
    print("=" * 80, flush=True)

    # Run strictly controlled A/B comparison:
    # A: Original chunk text
    # B: Contextualized chunk text (Section: <heading>\n\n<chunk>)
    # Everything else IDENTICAL.

    ab_ranks = {"A_original": [], "B_contextualized": []}

    for gq in gold_queries:
        q = gq["query"]
        sub = gq["gold_substring"]
        q_emb = model.encode(BGE_PREFIX + q, normalize_embeddings=True)

        # Rank with A (original embeddings)
        scores_a = rank_dense_scores(q_emb, orig_embs)
        ranked_a = [idx for idx, _ in scores_a]
        rank_a, matched_doc_a = find_gold(ranked_a, original_texts, sub)
        ab_ranks["A_original"].append((rank_a, matched_doc_a))

        # Rank with B (contextualized embeddings)
        scores_b = rank_dense_scores(q_emb, cont_embs)
        ranked_b = [idx for idx, _ in scores_b]
        rank_b, matched_doc_b = find_gold(ranked_b, original_texts, sub)
        ab_ranks["B_contextualized"].append((rank_b, matched_doc_b))

    print(f"\n{'#':<3} {'Query':<50} {'A (Orig)':<10} {'B (Cont)':<10} {'Diff (A-B)':<10}")
    print("-" * 85, flush=True)

    ranks_a_only = [r[0] for r in ab_ranks["A_original"]]
    ranks_b_only = [r[0] for r in ab_ranks["B_contextualized"]]

    for i, gq in enumerate(gold_queries):
        ra = ranks_a_only[i]
        rb = ranks_b_only[i]
        diff_str = f"{ra - rb:+d}" if ra is not None and rb is not None else "N/A"
        print(f"{i+1:<3} {gq['query'][:48]:<50} {str(ra):<10} {str(rb):<10} {diff_str:<10}", flush=True)

    metrics_a = compute_metrics(ranks_a_only)
    metrics_b = compute_metrics(ranks_b_only)

    print("\n--- Summary Metrics ---", flush=True)
    print(f"{'Condition':<25} {'Recall@1':>10} {'Recall@5':>10} {'Recall@10':>10} {'MRR':>10}")
    print("-" * 70, flush=True)
    print(f"{'A: Original Text':<25} {metrics_a['recall@1']:>10.3f} {metrics_a['recall@5']:>10.3f} {metrics_a['recall@10']:>10.3f} {metrics_a['MRR']:>10.4f}")
    print(f"{'B: Section Context':<25} {metrics_b['recall@1']:>10.3f} {metrics_b['recall@5']:>10.3f} {metrics_b['recall@10']:>10.3f} {metrics_b['MRR']:>10.4f}")

    # Inspect per-query details where differences occur
    print("\n--- Detailed Inspection for Query 1 ('main contribution') ---", flush=True)
    q1 = gold_queries[0]["query"]
    q1_sub = gold_queries[0]["gold_substring"]
    q1_emb = model.encode(BGE_PREFIX + q1, normalize_embeddings=True)

    print("Condition A (Original Text) Top-10 for Query 1:")
    scores_a1 = rank_dense_scores(q1_emb, orig_embs)[:10]
    for r, (idx, sim) in enumerate(scores_a1, 1):
        s = stored_chunks[idx]
        has_gold = "***" if q1_sub.lower() in original_texts[idx].lower() else "   "
        print(f"  {r:>2}. [sim={sim:.4f}] {s['id']} (sec={s['metadata']['section']}, p={s['metadata']['page']}) {has_gold} {repr(original_texts[idx][:80])}")

    print("\nCondition B (Section Context) Top-10 for Query 1:")
    scores_b1 = rank_dense_scores(q1_emb, cont_embs)[:10]
    for r, (idx, sim) in enumerate(scores_b1, 1):
        s = stored_chunks[idx]
        has_gold = "***" if q1_sub.lower() in original_texts[idx].lower() else "   "
        print(f"  {r:>2}. [sim={sim:.4f}] {s['id']} (sec={s['metadata']['section']}, p={s['metadata']['page']}) {has_gold} {repr(contextualized_texts[idx][:90])}")

    # Save clean A/B results snapshot
    ab_snapshot_path = os.path.join(os.path.dirname(__file__), "ab_section_context_snapshot.json")
    with open(ab_snapshot_path, "w", encoding="utf-8") as f:
        json.dump({
            "A_original": {"metrics": metrics_a, "ranks": ranks_a_only},
            "B_contextualized": {"metrics": metrics_b, "ranks": ranks_b_only},
        }, f, indent=2)
    print(f"\nSaved A/B snapshot to {ab_snapshot_path}", flush=True)

if __name__ == "__main__":
    main()
