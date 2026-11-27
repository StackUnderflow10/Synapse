from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL

class EmbeddingService:

    def __init__(self):

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

    def embed_documents(self, texts):

        return self.model.encode(
            texts,
            normalize_embeddings=True
        ).tolist()

    def embed_query(self, query):
        query = (
            "Represent this sentence for searching relevant passages: "
            + query
        )

        return self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()