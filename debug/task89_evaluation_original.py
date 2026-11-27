"""
Task 8 & 9: Gold queries evaluation, baseline metrics, and experiments.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

GOLD_QUERIES = [
    {
        "query": "What is the main contribution of the paper?",
        "gold_substring": "first transduction model relying entirely on self-attention"
    },
    {
        "query": "What is multi-head attention?",
        "gold_substring": "linearly project the queries, keys and values"
    },
    {
        "query": "How many layers does the encoder have?",
        "gold_substring": "N = 6"
    },
    {
        "query": "What optimizer was used for training?",
        "gold_substring": "Adam"
    },
    {
        "query": "What BLEU score did the big model get on English-to-German?",
        "gold_substring": "28.4"
    },
    {
        "query": "Why are dot products scaled in the attention mechanism?",
        "gold_substring": "1/\u221adk"  # will also check for "sqrt" and "scale"
    },
    {
        "query": "What is the purpose of positional encoding?",
        "gold_substring": "positional encodings"
    },
    {
        "query": "How does the decoder prevent attending to future positions?",
        "gold_substring": "mask"
    },
    {
        "query": "What training data was used for English-to-German translation?",
        "gold_substring": "WMT"
    },
    {
        "query": "What is the dimensionality of the model?",
        "gold_substring": "dmodel = 512"
    }
]

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def compute_metrics(results_per_query):
    """Given list of (gold_rank_or_None) per query, compute recall@1,5,10 and MRR."""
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

def find_gold_rank(ranked_indices, stored, gold_substring, texts=None):
    """Find the rank (1-indexed) of the first chunk containing the gold substring."""
    gold_lower = gold_substring.lower()
    variants = [gold_lower]
    if "√" in gold_lower or "sqrt" in gold_lower:
        variants.extend(["sqrt", "scale the dot products", "1/√", "scaling factor"])

    for rank_idx, stored_idx in enumerate(ranked_indices):
        doc = texts[stored_idx] if texts is not None else stored[stored_idx]["document"]
        doc_lower = doc.lower()
        for v in variants:
            if v in doc_lower:
                return rank_idx + 1
    return None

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

    # Use the supplied embedding set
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


def main():
    # Load stored chunks
    with open(os.path.join(os.path.dirname(__file__), "stored_chunks.json"), encoding="utf-8") as f:
        stored = json.load(f)
    
    # Load noisy IDs
    with open(os.path.join(os.path.dirname(__file__), "noisy_ids.json")) as f:
        noisy_ids = set(json.load(f))
    
    # Save gold queries
    gold_path = os.path.join(os.path.dirname(__file__), "gold_queries.json")
    with open(gold_path, "w", encoding="utf-8") as f:
        json.dump(GOLD_QUERIES, f, indent=2)
    print(f"Wrote {gold_path}")
    
    # Load model and embed everything fresh
    print(f"Loading model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    
    print(f"Embedding {len(stored)} documents...")

    # B: Contextualized documents
    contextualized_texts = [
        s["document"] for s in stored
    ]

    # A: Original documents without section prefixes
    original_texts = []

    for s in stored:
        prefix = f"Section: {s['metadata']['section']}\n\n"
        text = s["document"]

        if text.startswith(prefix):
            text = text[len(prefix):]

        original_texts.append(text)

    n_stripped = sum(o != c for o, c in zip(original_texts, contextualized_texts))
    print(f"Prefix stripped from {n_stripped}/{len(stored)} documents")
    if n_stripped != len(stored):
            raise SystemExit(
                "Not every document had the expected 'Section:' prefix. "
                "Re-dump stored_chunks.json after re-ingestion and check the prefix format."
            )

    # Generate both embedding sets
    print("Generating original embeddings...")
    original_embeddings = model.encode(
        original_texts,
        normalize_embeddings=True
    )

    print("Generating contextualized embeddings...")
    contextualized_embeddings = model.encode(
        contextualized_texts,
        normalize_embeddings=True
    )

    print("Both embedding sets generated.")

    
    # Identify front_matter and references IDs
    frontmatter_ref_ids = set(
        s["id"] for s in stored 
        if s["metadata"]["section"] in ("front_matter", "references")
    )

    attention_visualization_ids = set(
        s["id"] for s in stored
        if s["metadata"]["section"] == "attention_visualizations"
    )
    
    # ========================================
    # EXPERIMENT DEFINITIONS
    # ========================================
    experiments = {
        "A_baseline_with_prefix": {"use_prefix": True, "exclude_ids": None},
        "B_without_prefix": {"use_prefix": False, "exclude_ids": None},
        "C_exclude_noisy": {"use_prefix": True, "exclude_ids": noisy_ids},
        "D_exclude_frontmatter_refs": {"use_prefix": True, "exclude_ids": frontmatter_ref_ids},
        "E_exclude_attention_visualizations": {
            "use_prefix": True,
            "exclude_ids": attention_visualization_ids
        },
    }
    
    all_results = {}
    
    for exp_name, params in experiments.items():
        print(f"\n{'=' * 70}")
        print(f"EXPERIMENT: {exp_name}")
        print(f"{'=' * 70}")
        
        gold_ranks = []
        
        for gq in GOLD_QUERIES:
            query = gq["query"]
            gold_sub = gq["gold_substring"]
            
            ranked = rank_dense(
                stored,
                model,
                query,
                use_prefix=params["use_prefix"],
                exclude_ids=params["exclude_ids"],
                doc_embeddings=contextualized_embeddings
            )
            
            gold_rank = find_gold_rank(
                [idx for idx, _ in ranked], stored, gold_sub
            )
            gold_ranks.append(gold_rank)
            
            # Print top 10 for this query
            print(f"\nQuery: {query}")
            print(f"Gold substring: {gold_sub}")
            print(f"Gold rank: {gold_rank}")
            print(f"{'Rank':<5} {'Dist':>8} {'Section':<25} {'Page':>4}  Snippet")
            for rank_idx in range(min(10, len(ranked))):
                idx, sim = ranked[rank_idx]
                s = stored[idx]
                snippet = s["document"][:150].replace("\n", " ")
                is_gold = "***" if (gold_rank and rank_idx + 1 == gold_rank) else "   "
                print(f"{rank_idx+1:<5} {sim:>8.5f} {s['metadata']['section']:<25} "
                      f"{s['metadata']['page']:>4}  {is_gold} {snippet}")
        
        metrics = compute_metrics(gold_ranks)
        all_results[exp_name] = {
            "metrics": metrics,
            "gold_ranks": gold_ranks
        }
        print(f"\n--- Metrics for {exp_name} ---")
        for k, v in metrics.items():
            print(f"  {k}: {v:.3f}")

# ========================================
# EXPERIMENT: Original vs Contextualized
# ========================================

    # ========================================
    # A/B: original text vs section context
    # ========================================
    print(f"\n{'=' * 70}")
    print("A/B: original text vs section context")
    print(f"{'=' * 70}")

    ab_results = {}

    for name, embeddings in [
        ("A_original_text", original_embeddings),
        ("B_section_context", contextualized_embeddings),
    ]:
        gold_ranks = []
        for gq in GOLD_QUERIES:
            ranked = rank_dense(
                stored, model, gq["query"],
                use_prefix=True,
                exclude_ids=None,
                doc_embeddings=embeddings,
            )
            gold_ranks.append(
                find_gold_rank(
                    [i for i, _ in ranked], stored, gq["gold_substring"],
                    texts=original_texts,
                )
            )
        ab_results[name] = {"metrics": compute_metrics(gold_ranks), "gold_ranks": gold_ranks}
        all_results[name] = ab_results[name]

        ranks_a = ab_results["A_original_text"]["gold_ranks"]
        ranks_b = ab_results["B_section_context"]["gold_ranks"]

        print(f"\n{'Query':<58} {'A':>5} {'B':>5} {'A-B':>5}")
        for gq, ra, rb in zip(GOLD_QUERIES, ranks_a, ranks_b):
            diff = f"{ra - rb:+d}" if ra is not None and rb is not None else "n/a"
            print(f"{gq['query'][:56]:<58} {str(ra):>5} {str(rb):>5} {diff:>5}")

        def _r(x):
            return float("inf") if x is None else x

        b_better = sum(_r(b) < _r(a) for a, b in zip(ranks_a, ranks_b))
        a_better = sum(_r(a) < _r(b) for a, b in zip(ranks_a, ranks_b))
        print(f"\nB better on {b_better} queries, A better on {a_better}, "
            f"tied on {len(ranks_a) - a_better - b_better}")
        for name in ab_results:
            print(name, ab_results[name]["metrics"])



    # ========================================
    # EXPERIMENT E: BM25
    # ========================================
    print(f"\n{'=' * 70}")
    print("EXPERIMENT: E_bm25")
    print(f"{'=' * 70}")
    
    try:
        from rank_bm25 import BM25Okapi
        
        tokenized = [s["document"].lower().split() for s in stored]
        bm25 = BM25Okapi(tokenized)
        
        gold_ranks_bm25 = []
        bm25_rankings = {}
        
        for gq in GOLD_QUERIES:
            query = gq["query"]
            gold_sub = gq["gold_substring"]
            
            query_tokens = query.lower().split()
            scores = bm25.get_scores(query_tokens)
            ranked_indices = np.argsort(-scores)
            
            gold_rank = find_gold_rank(ranked_indices.tolist(), stored, gold_sub)
            gold_ranks_bm25.append(gold_rank)
            bm25_rankings[query] = ranked_indices.tolist()
            
            print(f"\nQuery: {query}")
            print(f"Gold rank: {gold_rank}")
            print(f"{'Rank':<5} {'Score':>8} {'Section':<25} {'Page':>4}  Snippet")
            for rank_idx in range(min(10, len(ranked_indices))):
                idx = ranked_indices[rank_idx]
                s = stored[idx]
                snippet = s["document"][:150].replace("\n", " ")
                is_gold = "***" if (gold_rank and rank_idx + 1 == gold_rank) else "   "
                print(f"{rank_idx+1:<5} {scores[idx]:>8.3f} {s['metadata']['section']:<25} "
                      f"{s['metadata']['page']:>4}  {is_gold} {snippet}")
        
        metrics_bm25 = compute_metrics(gold_ranks_bm25)
        all_results["E_bm25"] = {"metrics": metrics_bm25, "gold_ranks": gold_ranks_bm25}
        print(f"\n--- Metrics for E_bm25 ---")
        for k, v in metrics_bm25.items():
            print(f"  {k}: {v:.3f}")
        
        # ========================================
        # EXPERIMENT F: Hybrid (RRF of dense + BM25)
        # ========================================
        print(f"\n{'=' * 70}")
        print("EXPERIMENT: F_hybrid_rrf")
        print(f"{'=' * 70}")
        
        gold_ranks_hybrid = []
        k_rrf = 60  # standard RRF constant
        
        for gq in GOLD_QUERIES:
            query = gq["query"]
            gold_sub = gq["gold_substring"]
            
            # Dense ranking
            dense_ranked = rank_dense(stored, model, query, use_prefix=True,doc_embeddings=contextualized_embeddings)
            dense_rank_map = {}
            for rank_idx, (idx, _) in enumerate(dense_ranked):
                dense_rank_map[idx] = rank_idx + 1
            
            # BM25 ranking
            query_tokens = query.lower().split()
            bm25_scores = bm25.get_scores(query_tokens)
            bm25_ranked = np.argsort(-bm25_scores)
            bm25_rank_map = {}
            for rank_idx, idx in enumerate(bm25_ranked):
                bm25_rank_map[idx] = rank_idx + 1
            
            # RRF fusion
            rrf_scores = {}
            for idx in range(len(stored)):
                dense_r = dense_rank_map.get(idx, len(stored))
                bm25_r = bm25_rank_map.get(idx, len(stored))
                rrf_scores[idx] = 1.0 / (k_rrf + dense_r) + 1.0 / (k_rrf + bm25_r)
            
            hybrid_ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])
            hybrid_indices = [idx for idx, _ in hybrid_ranked]
            
            gold_rank = find_gold_rank(hybrid_indices, stored, gold_sub)
            gold_ranks_hybrid.append(gold_rank)
            
            print(f"\nQuery: {query}")
            print(f"Gold rank: {gold_rank}")
            print(f"{'Rank':<5} {'RRF':>8} {'Section':<25} {'Page':>4}  Snippet")
            for rank_idx in range(min(10, len(hybrid_ranked))):
                idx, rrf = hybrid_ranked[rank_idx]
                s = stored[idx]
                snippet = s["document"][:150].replace("\n", " ")
                is_gold = "***" if (gold_rank and rank_idx + 1 == gold_rank) else "   "
                print(f"{rank_idx+1:<5} {rrf:>8.5f} {s['metadata']['section']:<25} "
                      f"{s['metadata']['page']:>4}  {is_gold} {snippet}")
        
        metrics_hybrid = compute_metrics(gold_ranks_hybrid)
        all_results["F_hybrid_rrf"] = {"metrics": metrics_hybrid, "gold_ranks": gold_ranks_hybrid}
        print(f"\n--- Metrics for F_hybrid_rrf ---")
        for k, v in metrics_hybrid.items():
            print(f"  {k}: {v:.3f}")
        
    except ImportError:
        print("rank_bm25 not installed, skipping BM25 and hybrid experiments")
        all_results["E_bm25"] = {"error": "rank_bm25 not installed"}
        all_results["F_hybrid_rrf"] = {"error": "rank_bm25 not installed"}
    
    # ========================================
    # EXPERIMENT G: Cross-encoder reranking
    # ========================================
    print(f"\n{'=' * 70}")
    print("EXPERIMENT: G_cross_encoder_rerank")
    print(f"{'=' * 70}")
    
    try:
        from sentence_transformers import CrossEncoder
        
        reranker = CrossEncoder("BAAI/bge-reranker-base")
        
        gold_ranks_rerank = []
        
        for gq in GOLD_QUERIES:
            query = gq["query"]
            gold_sub = gq["gold_substring"]
            
            # Get top 20 from dense
            dense_ranked = rank_dense(stored, model, query, use_prefix=True,doc_embeddings=contextualized_embeddings)
            top20_indices = [idx for idx, _ in dense_ranked[:20]]
            
            # Cross-encode
            pairs = [(query, stored[idx]["document"]) for idx in top20_indices]
            rerank_scores = reranker.predict(pairs)
            
            # Rerank
            reranked = sorted(zip(top20_indices, rerank_scores), key=lambda x: -x[1])
            reranked_indices = [idx for idx, _ in reranked]
            
            gold_rank = find_gold_rank(reranked_indices, stored, gold_sub)
            gold_ranks_rerank.append(gold_rank)
            
            print(f"\nQuery: {query}")
            print(f"Gold rank: {gold_rank}")
            print(f"{'Rank':<5} {'Score':>8} {'Section':<25} {'Page':>4}  Snippet")
            for rank_idx in range(min(10, len(reranked))):
                idx, score = reranked[rank_idx]
                s = stored[idx]
                snippet = s["document"][:150].replace("\n", " ")
                is_gold = "***" if (gold_rank and rank_idx + 1 == gold_rank) else "   "
                print(f"{rank_idx+1:<5} {score:>8.4f} {s['metadata']['section']:<25} "
                      f"{s['metadata']['page']:>4}  {is_gold} {snippet}")
        
        metrics_rerank = compute_metrics(gold_ranks_rerank)
        all_results["G_cross_encoder_rerank"] = {"metrics": metrics_rerank, "gold_ranks": gold_ranks_rerank}
        print(f"\n--- Metrics for G_cross_encoder_rerank ---")
        for k, v in metrics_rerank.items():
            print(f"  {k}: {v:.3f}")
        
    except Exception as e:
        print(f"Cross-encoder reranking failed: {e}")
        all_results["G_cross_encoder_rerank"] = {"error": str(e)}
    
    # ========================================
    # SUMMARY TABLE
    # ========================================
    print(f"\n\n{'=' * 70}")
    print("SUMMARY TABLE")
    print(f"{'=' * 70}")
    
    print(f"\n{'Experiment':<35} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'MRR':>6}")
    print("-" * 65)
    for exp_name, data in all_results.items():
        if "error" in data:
            print(f"{exp_name:<35} {'N/A':>6} {'N/A':>6} {'N/A':>6} {'N/A':>6}  ({data['error']})")
        else:
            m = data["metrics"]
            print(f"{exp_name:<35} {m['recall@1']:>6.3f} {m['recall@5']:>6.3f} "
                  f"{m['recall@10']:>6.3f} {m['MRR']:>6.3f}")
    
    # Save all results
    results_path = os.path.join(os.path.dirname(__file__), "experiment_results.json")
    # Convert for JSON serialization
    serializable = {}
    for k, v in all_results.items():
        serializable[k] = {}
        for k2, v2 in v.items():
            if k2 == "gold_ranks":
                serializable[k][k2] = [r if r is not None else "not_found" for r in v2]
            else:
                serializable[k][k2] = v2
    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nWrote {results_path}")

if __name__ == "__main__":
    main()
