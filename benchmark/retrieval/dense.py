"""
In-memory Dense retriever for Gate 1 benchmark using BAAI/bge-small-en-v1.5.
"""
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    """In-memory normalized cosine-similarity retriever matching production EmbeddingService."""

    def __init__(
        self,
        chunks: list[dict],
        model_name: str = EMBEDDING_MODEL,
        model=None,
        offline: bool = True,
    ):
        self.chunks = list(chunks)
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        self.model_name = model_name

        if model is not None:
            self.model = model
        else:
            if offline:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            self.model = SentenceTransformer(model_name, local_files_only=offline)

        texts = [c["text"] for c in self.chunks]
        if texts:
            embs = self.model.encode(texts, normalize_embeddings=True)
            self.doc_embeddings = np.asarray(embs, dtype=np.float32)
        else:
            self.doc_embeddings = np.zeros((0, 0), dtype=np.float32)

    def rank(self, query: str) -> list[dict]:
        """Return all chunks sorted deterministically by (-cosine_similarity, chunk_id)."""
        if not self.chunks:
            return []

        prefixed = BGE_QUERY_PREFIX + query
        q_emb = np.asarray(
            self.model.encode(prefixed, normalize_embeddings=True),
            dtype=np.float32,
        )
        scores = self.doc_embeddings @ q_emb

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

    def model_info(self) -> dict:
        max_seq = getattr(self.model, "max_seq_length", None)
        tok = getattr(self.model, "tokenizer", None)
        tok_max = getattr(tok, "model_max_length", None) if tok is not None else None
        return {
            "model_name": self.model_name,
            "max_seq_length": int(max_seq) if max_seq is not None else None,
            "tokenizer_model_max_length": int(tok_max) if tok_max is not None else None,
            "query_prefix": BGE_QUERY_PREFIX,
            "normalize_embeddings": True,
        }
