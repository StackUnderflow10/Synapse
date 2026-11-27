"""
Task 9e: Cross-encoder reranking experiment.
Reranks top-20 dense results using BAAI/bge-reranker-base.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentence_transformers import SentenceTransformer, CrossEncoder
from app.config import EMBEDDING_MODEL

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

GOLD_QUERIES = [
    {"query": "What is the main contribution of the paper?", "gold_substring": "first transduction model relying entirely on self-attention"},
    {"query": "What is multi-head attention?", "gold_substring": "linearly project the queries, keys and values"},
    {"query": "How many layers does the encoder have?", "gold_substring": "N = 6"},
    {"query": "What optimizer was used for training?", "gold_substring": "Adam"},
    {"query": "What BLEU score did the big model get on English-to-German?", "gold_substring": "28.4"},
    {"query": "Why are dot products scaled in the attention mechanism?", "gold_substring": "1/\u221adk"},
    {"query": "What is the purpose of positional encoding?", "gold_substring": "positional encodings"},
    {"query": "How does the decoder prevent attending to future positions?", "gold_substring": "mask"},
    {"query": "What training data was used for English-to-German translation?", "gold_substring": "WMT"},
    {"query": "What is the dimensionality of the model?", "gold_substring": "dmodel = 512"},
]

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def find_gold_rank(ranked_indices, stored, gold_substring):
    gold_lower = gold_substring.lower()
    variants = [gold_lower]
    if "\u221a" in gold_lower or "sqrt" in gold_lower:
        variants.extend(["sqrt", "scale the dot products", "1/\u221a", "scaling factor"])
    for rank_idx, stored_idx in enumerate(ranked_indices):
        doc_lower = stored[stored_idx]["document"].lower()
        for v in variants:
            if v in doc_lower:
                return rank_idx + 1
    return None

def compute_metrics(ranks):
    r1, r5, r10, mrr_sum = 0, 0, 0, 0.0
    n = len(ranks)
    for rank in ranks:
        if rank is not None:
            if rank <= 1: r1 += 1
            if rank <= 5: r5 += 1
            if rank <= 10: r10 += 1
            mrr_sum += 1.0 / rank
    return {"recall@1": r1/n, "recall@5": r5/n, "recall@10": r10/n, "MRR": mrr_sum/n}

def main():
    with open(os.path.join(os.path.dirname(__file__), "stored_chunks.json"), encoding="utf-8") as f:
        stored = json.load(f)

    print("Loading bi-encoder...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding documents...")
    doc_texts = [s["document"] for s in stored]
    doc_embeddings = model.encode(doc_texts, normalize_embeddings=True)
    for i, s in enumerate(stored):
        s["fresh_embedding"] = doc_embeddings[i]

    print("Loading cross-encoder (BAAI/bge-reranker-base)...")
    reranker = CrossEncoder("BAAI/bge-reranker-base")

    gold_ranks = []
    for gq in GOLD_QUERIES:
        query = gq["query"]
        gold_sub = gq["gold_substring"]

        # Dense top-20
        q_emb = model.encode(BGE_PREFIX + query, normalize_embeddings=True)
        scores = [(i, cosine_sim(q_emb, stored[i]["fresh_embedding"])) for i in range(len(stored))]
        scores.sort(key=lambda x: -x[1])
        top20_indices = [idx for idx, _ in scores[:20]]

        # Cross-encoder rerank
        pairs = [(query, stored[idx]["document"]) for idx in top20_indices]
        rerank_scores = reranker.predict(pairs)
        reranked = sorted(zip(top20_indices, rerank_scores), key=lambda x: -x[1])
        reranked_indices = [idx for idx, _ in reranked]

        gold_rank = find_gold_rank(reranked_indices, stored, gold_sub)
        gold_ranks.append(gold_rank)

        print(f"\nQuery: {query}")
        print(f"Gold rank: {gold_rank}")
        print(f"{'Rank':<5} {'Score':>8} {'Section':<25} {'Page':>4}  Snippet")
        for rank_idx in range(min(10, len(reranked))):
            idx, score = reranked[rank_idx]
            s = stored[idx]
            snippet = s["document"][:120].replace("\n", " ")
            is_gold = "***" if (gold_rank and rank_idx + 1 == gold_rank) else "   "
            print(f"{rank_idx+1:<5} {score:>8.4f} {s['metadata']['section']:<25} "
                  f"{s['metadata']['page']:>4}  {is_gold} {snippet}")

    metrics = compute_metrics(gold_ranks)
    print(f"\n--- Metrics for G_cross_encoder_rerank ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")

    # Update experiment_results.json
    results_path = os.path.join(os.path.dirname(__file__), "experiment_results.json")
    with open(results_path, encoding="utf-8") as f:
        all_results = json.load(f)
    all_results["G_cross_encoder_rerank"] = {
        "metrics": metrics,
        "gold_ranks": [r if r is not None else "not_found" for r in gold_ranks]
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nUpdated {results_path}")

if __name__ == "__main__":
    main()
