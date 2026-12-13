
from typing import Any

from app.services.embedding import EmbeddingService


def prepare_chunks_for_retrieval(
    chunks: list[dict[str, Any]],
    embedding_service: EmbeddingService
) -> list[dict[str, Any]]:

    if not chunks:
        return []

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_service.generate_embeddings(texts)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Number of embeddings must match number of chunks."
        )

    enriched_chunks = []

    for chunk, embedding in zip(chunks, embeddings):

        enriched_chunk = {
            **chunk,
            "embedding": embedding
        }

        enriched_chunks.append(enriched_chunk)

    return enriched_chunks
