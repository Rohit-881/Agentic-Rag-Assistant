
from typing import Any

from app.services.embedding import EmbeddingService
from app.services.vector_store import ChromaVectorStore


def retrieve_relevant_chunks(
    query: str,
    embedding_service: EmbeddingService,
    vector_store: ChromaVectorStore,
    top_k: int = 3
) -> list[dict[str, Any]]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Step 1: Generate an embedding for the user's question.
    query_embedding = embedding_service.generate_embedding(
        query.strip()
    )

    # Step 2: Search the persistent vector database.
    results = vector_store.search_by_embedding(
        query_embedding=query_embedding,
        top_k=top_k
    )

    return results
