
from typing import Any


def build_context(
    retrieved_chunks: list[dict[str, Any]]
) -> str:

    if not retrieved_chunks:
        return ""

    context_parts = []

    for chunk in retrieved_chunks:

        text = chunk.get("text", "")
        metadata = chunk.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        if not text or not text.strip():
            continue

        # Assign numbering only after validating the chunk.
        context_index = len(context_parts) + 1

        source_filename = metadata.get(
            "source_filename",
            "Unknown source"
        )

        page_number = metadata.get(
            "page_number",
            "Unknown page"
        )

        chunk_index = metadata.get(
            "chunk_index",
            "Unknown chunk"
        )

        context_part = (
            f"[Context {context_index}]\n"
            f"Source: {source_filename}\n"
            f"Page: {page_number}\n"
            f"Chunk: {chunk_index}\n"
            f"Content: {text.strip()}"
        )

        context_parts.append(context_part)

    return "\n\n".join(context_parts)
