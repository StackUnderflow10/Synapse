"""
In-memory BM25 retriever for Gate 1 benchmark (preregistered BM25Okapi over full chunk text).
"""
import re

from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    """Preregistered alphanumeric lowercase tokenizer: re.findall(r'[a-z0-9]+', text.lower())."""
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """In-memory BM25Okapi (k1=1.5, b=0.75) indexing full stored chunk text."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        self.k1 = k1
        self.b = b
        self.tokenized_corpus = [tokenize_bm25(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b) if self.chunks else None

    def rank(self, query: str) -> list[dict]:
        """Return all chunks sorted deterministically by (-bm25_score, chunk_id)."""
        if not self.chunks or self.bm25 is None:
            return []

        q_tokens = tokenize_bm25(query)
        scores = self.bm25.get_scores(q_tokens)
        indices = sorted(
            range(len(self.chunks)),
            key=lambda i: (-float(scores[i]), self.chunk_ids[i]),
        )
        return [
            {
                "rank": pos,
                "chunk_id": self.chunk_ids[i],
                "paper_id": self.chunks[i]["paper_id"],
                "section": self.chunks[i]["section"],
                "page": self.chunks[i]["page"],
                "score": round(float(scores[i]), 6),
            }
            for pos, i in enumerate(indices, start=1)
        ]
