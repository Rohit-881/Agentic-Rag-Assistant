
from typing import Any

from app.services.embedding import EmbeddingService


def search_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    top_k: int = 3
) -> list[dict[str, Any]]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not chunks:
        return []

    query_embedding = embedding_service.generate_embedding(query)

    results = []

    for chunk in chunks:

        if "embedding" not in chunk:
            raise ValueError("Every chunk must contain an embedding.")

        similarity = embedding_service.calculate_similarity(
            query_embedding,
            chunk["embedding"]
        )

        result = {
            **chunk,
            "similarity_score": similarity
        }

        results.append(result)

    results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    return results[:top_k]
