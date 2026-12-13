
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingService:

    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def generate_embedding(self, text: str) -> list[float]:

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.tolist()

    
    def generate_embeddings(
        self,
        texts: list[str],
        batch_size: int = 32
    ) -> list[list[float]]:

        if not texts:
            raise ValueError("Text list cannot be empty.")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values.")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.tolist()


    def calculate_similarity(
        self,
        embedding1: list[float],
        embedding2: list[float]
    ) -> float:

        if len(embedding1) == 0 or len(embedding2) == 0:
            raise ValueError("Embeddings cannot be empty.")

        if len(embedding1) != len(embedding2):
            raise ValueError("Embedding dimensions must match.")

        vector1 = np.asarray(embedding1, dtype=np.float64)
        vector2 = np.asarray(embedding2, dtype=np.float64)

        if not np.all(np.isfinite(vector1)) or not np.all(np.isfinite(vector2)):
            raise ValueError("Embeddings must contain finite numbers.")

        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)

        if norm1 == 0 or norm2 == 0:
            raise ValueError("Zero vectors cannot be compared.")

        similarity = np.dot(vector1, vector2) / (norm1 * norm2)

        return float(similarity)
