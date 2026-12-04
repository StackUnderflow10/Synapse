"""
In-memory Hybrid RRF retriever for Gate 1 benchmark (preregistered k_rrf=60).
"""


class HybridRRFRetriever:
    """Fuses Dense and BM25 rankings via Reciprocal Rank Fusion with deterministic tie-breaking."""

    def __init__(self, chunks: list[dict], k_rrf: int = 60):
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        self.k_rrf = k_rrf

    def fuse(self, dense_ranking: list[dict], bm25_ranking: list[dict]) -> list[dict]:
        """
        Fuse two complete rankings over the same chunk corpus.
        Deterministic tie-break: (-rrf_score, dense_rank, bm25_rank, chunk_id).
        """
        if not self.chunks_by_id:
            return []

        fallback_rank = len(self.chunks_by_id) + 1
        dense_ranks = {item["chunk_id"]: int(item["rank"]) for item in dense_ranking}
        bm25_ranks = {item["chunk_id"]: int(item["rank"]) for item in bm25_ranking}

        scored = []
        for cid, chunk in self.chunks_by_id.items():
            dr = dense_ranks.get(cid, fallback_rank)
            br = bm25_ranks.get(cid, fallback_rank)
            rrf = (1.0 / (self.k_rrf + dr)) + (1.0 / (self.k_rrf + br))
            scored.append((cid, chunk, rrf, dr, br))

        scored.sort(key=lambda x: (-x[2], x[3], x[4], x[0]))
        return [
            {
                "rank": pos,
                "chunk_id": cid,
                "paper_id": chunk["paper_id"],
                "section": chunk["section"],
                "page": chunk["page"],
                "score": round(rrf, 8),
                "dense_rank": dr,
                "bm25_rank": br,
            }
            for pos, (cid, chunk, rrf, dr, br) in enumerate(scored, start=1)
        ]
