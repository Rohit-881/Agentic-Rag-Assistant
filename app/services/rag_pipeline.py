
from typing import Any

from app.services.embedding import EmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.retrieval import retrieve_relevant_chunks
from app.services.context_builder import build_context
from app.services.deepseek_service import DeepSeekService

def answer_question(
    question: str,
    embedding_service: EmbeddingService,
    vector_store: ChromaVectorStore,
    deepseek_service: DeepSeekService,
    top_k: int = 3,
) -> dict[str, Any]:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # 1. Retrieve relevant document chunks.
    retrieved_chunks = retrieve_relevant_chunks(
        query=question.strip(),
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=top_k,
    )

    # 2. Build context for DeepSeek.
    context = build_context(retrieved_chunks)

    # 3. Generate a grounded answer.
    answer = deepseek_service.generate_answer(
    question=question.strip(),
    context=context,
    )

    # 4. Extract unique source references.
    sources = []
    seen_sources = set()

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata") or {}

        filename = metadata.get("source_filename")
        page_number = metadata.get("page_number")

        if filename is None or page_number is None:
            continue

        source_key = (filename, page_number)

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "source_filename": filename,
                "page_number": page_number,
            })

    return {
        "answer": answer,
        "sources": sources,
    }
