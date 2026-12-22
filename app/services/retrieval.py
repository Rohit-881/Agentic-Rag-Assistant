from typing import Any

from app.services.embedding import EmbeddingService
from app.services.vector_store import ChromaVectorStore


def retrieve_relevant_chunks(
    query: str,
    embedding_service: EmbeddingService,
    vector_store: ChromaVectorStore,
    top_k: int = 3,
    similarity_threshold: float = 0.30
) -> list[dict[str, Any]]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError(
            "Similarity threshold must be between 0 and 1."
        )

    query_embedding = embedding_service.generate_embedding(
        query.strip()
    )

    results = vector_store.search_by_embedding(
        query_embedding=query_embedding,
        top_k=top_k
    )

    relevant_chunks = [
        chunk
        for chunk in results
        if chunk["similarity"] >= similarity_threshold
    ]

    return relevant_chunks