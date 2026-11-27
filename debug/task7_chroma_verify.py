"""
Task 7: H5 - Verify Chroma ranking vs brute-force numpy cosine similarity.
Check distance metric, normalization, embedding consistency.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL, CHROMA_DIR
import chromadb

QUERY = "What is the main contribution of the Attention Is All You Need paper?"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

def cosine_sim(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def l2_dist(a, b):
    return np.sqrt(np.sum((np.array(a) - np.array(b))**2))

def main():
    print("=" * 70)
    print("TASK 7: H5 - Chroma vs Brute-Force Verification")
    print("=" * 70)
    
    # Load stored chunks with embeddings
    with open(os.path.join(os.path.dirname(__file__), "stored_chunks.json"), encoding="utf-8") as f:
        stored = json.load(f)
    
    has_embeddings = stored[0]["embedding"] is not None
    print(f"Stored embeddings available: {has_embeddings}")
    
    # Load the embedding model independently
    print(f"\nLoading model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Check Chroma collection metadata
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name="research_papers")
    print(f"\nCollection metadata: {collection.metadata}")
    
    # Chroma default distance metric
    # ChromaDB defaults to L2 (squared L2) unless hnsw:space is set
    chroma_meta = collection.metadata or {}
    space = chroma_meta.get("hnsw:space", "l2 (DEFAULT - not explicitly set)")
    print(f"Distance metric (hnsw:space): {space}")
    
    # Embed query with and without BGE prefix
    q_with_prefix = model.encode(BGE_PREFIX + QUERY, normalize_embeddings=True)
    q_without_prefix = model.encode(QUERY, normalize_embeddings=True)
    
    print(f"\nQuery embedding norm (with prefix): {np.linalg.norm(q_with_prefix):.6f}")
    print(f"Query embedding norm (without prefix): {np.linalg.norm(q_without_prefix):.6f}")
    
    # Re-embed all documents
    print(f"\nRe-embedding all {len(stored)} documents...")
    doc_texts = [s["document"] for s in stored]
    doc_embeddings_fresh = model.encode(doc_texts, normalize_embeddings=True)
    
    # Check if stored embeddings match fresh ones
    if has_embeddings:
        mismatches = 0
        max_diff = 0
        for i in range(len(stored)):
            diff = np.max(np.abs(np.array(stored[i]["embedding"]) - doc_embeddings_fresh[i]))
            max_diff = max(max_diff, diff)
            if diff > 0.01:
                mismatches += 1
        print(f"Embedding mismatches (>0.01 max diff): {mismatches}")
        print(f"Max embedding difference: {max_diff:.8f}")
    
    # --- Brute-force ranking: cosine similarity ---
    print("\n--- Brute-force cosine similarity ranking (WITH prefix) ---")
    cosine_scores_with = []
    for i in range(len(stored)):
        emb = doc_embeddings_fresh[i]
        sim = cosine_sim(q_with_prefix, emb)
        cosine_scores_with.append((i, sim))
    cosine_scores_with.sort(key=lambda x: -x[1])
    
    print(f"\n{'Rank':<5} {'ID':<30} {'Section':<25} {'Page':>4} {'CosSim':>8} {'Snippet'}")
    for rank, (idx, sim) in enumerate(cosine_scores_with[:15]):
        s = stored[idx]
        snippet = s["document"][:80].replace("\n", " ")
        print(f"{rank+1:<5} {s['id']:<30} {s['metadata']['section']:<25} "
              f"{s['metadata']['page']:>4} {sim:>8.5f} {snippet}")
    
    # --- Brute-force ranking: L2 distance ---
    print("\n--- Brute-force L2 distance ranking (WITH prefix) ---")
    l2_scores_with = []
    for i in range(len(stored)):
        emb = doc_embeddings_fresh[i]
        dist = l2_dist(q_with_prefix, emb)
        l2_scores_with.append((i, dist))
    l2_scores_with.sort(key=lambda x: x[1])
    
    print(f"\n{'Rank':<5} {'ID':<30} {'Section':<25} {'Page':>4} {'L2Dist':>8} {'Snippet'}")
    for rank, (idx, dist) in enumerate(l2_scores_with[:15]):
        s = stored[idx]
        snippet = s["document"][:80].replace("\n", " ")
        print(f"{rank+1:<5} {s['id']:<30} {s['metadata']['section']:<25} "
              f"{s['metadata']['page']:>4} {dist:>8.5f} {snippet}")
    
    # --- Chroma's ranking ---
    print("\n--- Chroma's ranking (via collection.query) ---")
    results = collection.query(
        query_embeddings=[q_with_prefix.tolist()],
        n_results=15,
        include=["documents", "metadatas", "distances"]
    )
    
    print(f"\n{'Rank':<5} {'ID':<30} {'Section':<25} {'Page':>4} {'ChromaDist':>10} {'Snippet'}")
    for rank in range(len(results["ids"][0])):
        rid = results["ids"][0][rank]
        doc = results["documents"][0][rank]
        meta = results["metadatas"][0][rank]
        dist = results["distances"][0][rank]
        snippet = doc[:80].replace("\n", " ")
        print(f"{rank+1:<5} {rid:<30} {meta['section']:<25} "
              f"{meta['page']:>4} {dist:>10.5f} {snippet}")
    
    # --- Compare rankings ---
    print("\n--- Ranking comparison ---")
    chroma_ids = results["ids"][0]
    bf_cosine_ids = [stored[idx]["id"] for idx, _ in cosine_scores_with[:15]]
    bf_l2_ids = [stored[idx]["id"] for idx, _ in l2_scores_with[:15]]
    
    print(f"Chroma top-10 == BF-L2 top-10: {chroma_ids[:10] == bf_l2_ids[:10]}")
    print(f"Chroma top-10 == BF-cosine top-10: {chroma_ids[:10] == bf_cosine_ids[:10]}")
    
    # For normalized vectors: L2^2 = 2 - 2*cos_sim, so rankings should be same
    # Check if Chroma uses squared L2 or L2
    if len(results["distances"][0]) > 0 and has_embeddings:
        # Compute squared L2 for first result
        first_idx = next(i for i, s in enumerate(stored) if s["id"] == chroma_ids[0])
        sq_l2 = np.sum((q_with_prefix - doc_embeddings_fresh[first_idx])**2)
        l2 = np.sqrt(sq_l2)
        chroma_d = results["distances"][0][0]
        print(f"\nFirst result distances:")
        print(f"  Chroma distance: {chroma_d:.8f}")
        print(f"  Squared L2:      {sq_l2:.8f}")
        print(f"  L2:              {l2:.8f}")
        if abs(chroma_d - sq_l2) < 0.001:
            print("  -> Chroma uses SQUARED L2")
        elif abs(chroma_d - l2) < 0.001:
            print("  -> Chroma uses L2")
        else:
            print("  -> UNKNOWN metric!")
    
    # --- WITHOUT prefix ---
    print("\n\n--- Brute-force cosine ranking (WITHOUT BGE prefix) ---")
    cosine_scores_without = []
    for i in range(len(stored)):
        emb = doc_embeddings_fresh[i]
        sim = cosine_sim(q_without_prefix, emb)
        cosine_scores_without.append((i, sim))
    cosine_scores_without.sort(key=lambda x: -x[1])
    
    print(f"\n{'Rank':<5} {'ID':<30} {'Section':<25} {'Page':>4} {'CosSim':>8}")
    for rank, (idx, sim) in enumerate(cosine_scores_without[:15]):
        s = stored[idx]
        print(f"{rank+1:<5} {s['id']:<30} {s['metadata']['section']:<25} "
              f"{s['metadata']['page']:>4} {sim:>8.5f}")
    
    # Compare with/without prefix top-10
    with_ids = [stored[idx]["id"] for idx, _ in cosine_scores_with[:10]]
    without_ids = [stored[idx]["id"] for idx, _ in cosine_scores_without[:10]]
    print(f"\nTop-10 same set (with vs without prefix): {set(with_ids) == set(without_ids)}")
    print(f"Top-10 same order: {with_ids == without_ids}")
    
    # Check document embedding norms (should be ~1.0 if normalized)
    norms = [np.linalg.norm(doc_embeddings_fresh[i]) for i in range(len(stored))]
    print(f"\nDocument embedding norms: min={min(norms):.6f}, max={max(norms):.6f}, mean={np.mean(norms):.6f}")

if __name__ == "__main__":
    main()
