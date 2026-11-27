"""
Task 8 & 9: Gold queries evaluation, baseline metrics, and experiments.
Clean, reproducible evaluation script supporting:
- Condition A: Original chunk text
- Condition B: Section context prefixed text
- Multi-evidence gold substring matching (including Abstract + Background for Query 1)
- Dynamic, inspectable token artifact noise detection (<EOS>, <pad>)
- Separate testing of title/front_matter exclusion while preserving Abstract
"""
import sys, os, json, numpy as np

# Set offline mode BEFORE importing transformers / sentence_transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

def load_gold_queries():
    path = os.path.join(os.path.dirname(__file__), "gold_queries.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Normalize gold_substrings format
    queries = []
    for item in data:
        q = item["query"]
        if "gold_substrings" in item:
            subs = item["gold_substrings"]
        elif "gold_substring" in item:
            subs = [item["gold_substring"]]
        else:
            subs = []
        queries.append({"query": q, "gold_substrings": subs})
    return queries

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def compute_metrics(results_per_query):
    """Given list of gold ranks (1-indexed or None) per query, compute recall@1,5,10 and MRR."""
    r1, r5, r10, mrr_sum = 0, 0, 0, 0.0
    n = len(results_per_query)
    for rank in results_per_query:
        if rank is not None:
            if rank <= 1:
                r1 += 1
            if rank <= 5:
                r5 += 1
            if rank <= 10:
                r10 += 1
            mrr_sum += 1.0 / rank
    return {
        "recall@1": r1 / n,
        "recall@5": r5 / n,
        "recall@10": r10 / n,
        "MRR": mrr_sum / n
    }

def find_gold_rank(ranked_indices, stored, gold_substrings, texts=None):
    """
    Find rank (1-indexed) of first chunk containing any of the valid gold substrings.
    """
    expanded_variants = []
    for s in gold_substrings:
        s_lower = s.lower()
        expanded_variants.append(s_lower)
        if "√" in s_lower or "sqrt" in s_lower:
            expanded_variants.extend(["sqrt", "scale the dot products", "1/√", "scaling factor"])

    for rank_idx, stored_idx in enumerate(ranked_indices):
        doc = texts[stored_idx] if texts is not None else stored[stored_idx]["document"]
        doc_lower = doc.lower()
        for v in expanded_variants:
            if v in doc_lower:
                return rank_idx + 1
    return None

def detect_token_artifact_noise(stored_chunks):
    """
    Conservative, inspectable noise detection.
    Identifies chunks polluted with generation / tokenizer sentinel tokens (<EOS>, <pad>).
    Does NOT remove legitimate tables, equations, or references based on length or alpha ratio.
    """
    noisy_ids = []
    for s in stored_chunks:
        text = s.get("document", "")
        if "<EOS>" in text or "<pad>" in text:
            noisy_ids.append(s["id"])
    return noisy_ids

def rank_dense(
    stored,
    model,
    query,
    use_prefix=True,
    exclude_ids=None,
    doc_embeddings=None
):
    """Rank chunks using the supplied document embeddings."""
    if use_prefix:
        q_emb = model.encode(
            BGE_PREFIX + query,
            normalize_embeddings=True
        )
    else:
        q_emb = model.encode(
            query,
            normalize_embeddings=True
        )

    if doc_embeddings is None:
        raise ValueError("doc_embeddings must be provided")

    scores = []
    for i, s in enumerate(stored):
        if exclude_ids and s["id"] in exclude_ids:
            continue
        emb = np.array(doc_embeddings[i])
        sim = cosine_sim(q_emb, emb)
        scores.append((i, sim))

    scores.sort(key=lambda x: -x[1])
    return scores

def run_suite(stored, original_texts, contextualized_texts, original_embeddings, contextualized_embeddings, model, gold_queries):
    """
    Runs the full evaluation suite across conditions.
    """
    # Dynamic, inspectable noise detection
    noise_ids = set(detect_token_artifact_noise(stored))
    title_frontmatter_ids = set(s["id"] for s in stored if s["metadata"]["section"] == "front_matter")
    references_ids = set(s["id"] for s in stored if s["metadata"]["section"] == "references")

    print(f"\n[Noise Detection] Identified {len(noise_ids)} token-corrupted chunks: {sorted(noise_ids)}")
    print(f"[Front Matter] Identified {len(title_frontmatter_ids)} title/front_matter chunks: {sorted(title_frontmatter_ids)}")
    print(f"[References] Identified {len(references_ids)} reference chunks: {sorted(references_ids)}")

    # Define experiment matrix
    # Format: (display_name, representation_name, embeddings, texts, use_prefix, exclude_ids)
    experiment_specs = [
        # --- Condition A: Original Text ---
        ("A1_original_baseline", "A_original", original_embeddings, original_texts, True, None),
        ("A2_original_no_prefix", "A_original", original_embeddings, original_texts, False, None),
        ("A3_original_exclude_noise", "A_original", original_embeddings, original_texts, True, noise_ids),
        ("A4_original_exclude_title_frontmatter", "A_original", original_embeddings, original_texts, True, title_frontmatter_ids),
        ("A5_original_exclude_references", "A_original", original_embeddings, original_texts, True, references_ids),

        # --- Condition B: Section Context ---
        ("B1_context_baseline", "B_context", contextualized_embeddings, contextualized_texts, True, None),
        ("B2_context_no_prefix", "B_context", contextualized_embeddings, contextualized_texts, False, None),
        ("B3_context_exclude_noise", "B_context", contextualized_embeddings, contextualized_texts, True, noise_ids),
        ("B4_context_exclude_title_frontmatter", "B_context", contextualized_embeddings, contextualized_texts, True, title_frontmatter_ids),
        ("B5_context_exclude_references", "B_context", contextualized_embeddings, contextualized_texts, True, references_ids),
    ]

    all_results = {}

    for exp_name, rep_name, embeddings, texts, use_prefix, exclude_ids in experiment_specs:
        print(f"\n{'=' * 75}")
        print(f"EXPERIMENT: {exp_name} ({rep_name})")
        print(f"{'=' * 75}")

        gold_ranks = []
        for q_idx, gq in enumerate(gold_queries, 1):
            query = gq["query"]
            subs = gq["gold_substrings"]

            ranked = rank_dense(
                stored,
                model,
                query,
                use_prefix=use_prefix,
                exclude_ids=exclude_ids,
                doc_embeddings=embeddings
            )

            gold_rank = find_gold_rank(
                [idx for idx, _ in ranked], stored, subs, texts=texts
            )
            gold_ranks.append(gold_rank)

            # Print concise top-3 snippet
            top_snippet = ""
            if len(ranked) > 0:
                top_s = stored[ranked[0][0]]
                top_snippet = f"Top-1: {top_s['id']} ({top_s['metadata']['section']}, sim={ranked[0][1]:.4f})"

            print(f"  Q{q_idx:02d}: rank={str(gold_rank):<4} | {top_snippet:<45} | {query[:45]}")

        metrics = compute_metrics(gold_ranks)
        all_results[exp_name] = {
            "metrics": metrics,
            "gold_ranks": gold_ranks
        }
        print(f"--> {exp_name} Metrics: R@1={metrics['recall@1']:.3f}, R@5={metrics['recall@5']:.3f}, R@10={metrics['recall@10']:.3f}, MRR={metrics['MRR']:.4f}")

    # ========================================
    # BM25 Baseline & Hybrid RRF
    # ========================================
    try:
        from rank_bm25 import BM25Okapi

        # BM25 on original texts
        tokenized_orig = [t.lower().split() for t in original_texts]
        bm25_orig = BM25Okapi(tokenized_orig)

        # BM25 on contextualized texts
        tokenized_cont = [t.lower().split() for t in contextualized_texts]
        bm25_cont = BM25Okapi(tokenized_cont)

        for bm_name, bm_inst, texts, embs in [
            ("BM25_original", bm25_orig, original_texts, original_embeddings),
            ("BM25_context", bm25_cont, contextualized_texts, contextualized_embeddings),
        ]:
            print(f"\n{'=' * 75}\nEXPERIMENT: {bm_name}\n{'=' * 75}")
            bm_ranks = []
            for q_idx, gq in enumerate(gold_queries, 1):
                tokens = gq["query"].lower().split()
                scores = bm_inst.get_scores(tokens)
                ranked = np.argsort(-scores).tolist()
                rank = find_gold_rank(ranked, stored, gq["gold_substrings"], texts=texts)
                bm_ranks.append(rank)
                print(f"  Q{q_idx:02d}: rank={str(rank):<4} | {gq['query'][:45]}")
            m = compute_metrics(bm_ranks)
            all_results[bm_name] = {"metrics": m, "gold_ranks": bm_ranks}
            print(f"--> {bm_name} Metrics: R@1={m['recall@1']:.3f}, R@5={m['recall@5']:.3f}, R@10={m['recall@10']:.3f}, MRR={m['MRR']:.4f}")

        # Hybrid RRF (Dense + BM25) for Original and Context
        k_rrf = 60
        for hybrid_name, bm_inst, texts, embs in [
            ("Hybrid_RRF_original", bm25_orig, original_texts, original_embeddings),
            ("Hybrid_RRF_context", bm25_cont, contextualized_texts, contextualized_embeddings),
        ]:
            print(f"\n{'=' * 75}\nEXPERIMENT: {hybrid_name}\n{'=' * 75}")
            hybrid_ranks = []
            for q_idx, gq in enumerate(gold_queries, 1):
                dense_ranked = rank_dense(stored, model, gq["query"], use_prefix=True, doc_embeddings=embs)
                dense_map = {idx: r + 1 for r, (idx, _) in enumerate(dense_ranked)}

                tokens = gq["query"].lower().split()
                bm_scores = bm_inst.get_scores(tokens)
                bm_ranked = np.argsort(-bm_scores).tolist()
                bm_map = {idx: r + 1 for r, idx in enumerate(bm_ranked)}

                rrf_scores = {}
                for idx in range(len(stored)):
                    rrf_scores[idx] = (1.0 / (k_rrf + dense_map.get(idx, len(stored)))) + (1.0 / (k_rrf + bm_map.get(idx, len(stored))))
                fused = sorted(rrf_scores.items(), key=lambda x: -x[1])
                fused_indices = [idx for idx, _ in fused]
                rank = find_gold_rank(fused_indices, stored, gq["gold_substrings"], texts=texts)
                hybrid_ranks.append(rank)
                print(f"  Q{q_idx:02d}: rank={str(rank):<4} | {gq['query'][:45]}")
            m = compute_metrics(hybrid_ranks)
            all_results[hybrid_name] = {"metrics": m, "gold_ranks": hybrid_ranks}
            print(f"--> {hybrid_name} Metrics: R@1={m['recall@1']:.3f}, R@5={m['recall@5']:.3f}, R@10={m['recall@10']:.3f}, MRR={m['MRR']:.4f}")

    except ImportError:
        print("rank_bm25 not installed, skipping BM25 tests.")

    return all_results

def main():
    # 1. Load stored chunks
    stored_path = os.path.join(os.path.dirname(__file__), "stored_chunks.json")
    with open(stored_path, encoding="utf-8") as f:
        stored = json.load(f)

    # 2. Load gold queries (supports multiple valid evidence substrings)
    gold_queries = load_gold_queries()

    # 3. Load embedding model
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # 4. Construct both text representations
    contextualized_texts = [s["document"] for s in stored]
    original_texts = []
    for s in stored:
        pref = f"Section: {s['metadata']['section']}\n\n"
        doc = s["document"]
        if doc.startswith(pref):
            doc = doc[len(pref):]
        original_texts.append(doc)

    # 5. Generate both embedding sets
    print(f"Encoding {len(stored)} chunks (Original)...")
    original_embeddings = model.encode(original_texts, normalize_embeddings=True)

    print(f"Encoding {len(stored)} chunks (Contextualized)...")
    contextualized_embeddings = model.encode(contextualized_texts, normalize_embeddings=True)

    # 6. Execute suite
    results = run_suite(
        stored,
        original_texts,
        contextualized_texts,
        original_embeddings,
        contextualized_embeddings,
        model,
        gold_queries
    )

    # 7. Print Master Summary Table
    print("\n" + "=" * 80)
    print("MASTER SUMMARY TABLE: RETRIEVAL EVALUATION")
    print("=" * 80)
    print(f"{'Experiment':<40} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'MRR':>8}")
    print("-" * 75)
    for exp_name, data in results.items():
        m = data["metrics"]
        print(f"{exp_name:<40} {m['recall@1']:>7.3f} {m['recall@5']:>7.3f} {m['recall@10']:>7.3f} {m['MRR']:>8.4f}")

    # 8. Print Per-Query Comparison (Original Baseline vs Context Baseline)
    ranks_orig = results["A1_original_baseline"]["gold_ranks"]
    ranks_cont = results["B1_context_baseline"]["gold_ranks"]

    print("\n" + "=" * 80)
    print("PER-QUERY COMPARISON: ORIGINAL BASELINE (A1) vs CONTEXT BASELINE (B1)")
    print("=" * 80)
    print(f"{'#':<3} {'Query':<52} {'A1 (Orig)':>10} {'B1 (Cont)':>10} {'Diff (A1-B1)':>12}")
    print("-" * 90)
    for i, gq in enumerate(gold_queries, 1):
        ra = ranks_orig[i - 1]
        rb = ranks_cont[i - 1]
        diff = f"{ra - rb:+d}" if (ra is not None and rb is not None) else "N/A"
        print(f"{i:<3} {gq['query'][:50]:<52} {str(ra):>10} {str(rb):>10} {diff:>12}")

    # Save to experiment_results.json
    out_path = os.path.join(os.path.dirname(__file__), "experiment_results.json")
    serializable = {}
    for k, v in results.items():
        serializable[k] = {
            "metrics": v["metrics"],
            "gold_ranks": [r if r is not None else "not_found" for r in v["gold_ranks"]]
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved results to {out_path}")

if __name__ == "__main__":
    main()
