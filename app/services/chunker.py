
from typing import Any


def chunk_pages(
    pages: list[dict[str, Any]],
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """
    Split extracted PDF pages into smaller text chunks.

    Each chunk preserves its source filename and page number.
    """

    # Validate chunking configuration
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    chunks = []
    chunk_index = 0

    for page in pages:
        page_number = page["page_number"]
        text = page["text"]

        if not text or not text.strip():
            continue

        text = text.strip()
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)

            # Prefer splitting at a whitespace boundary.
            # Avoid producing very small chunks unnecessarily.
            if end < text_length:
                split_position = text.rfind(
                " ",
                start + max(chunk_overlap + 1, int(chunk_size * 0.8)),
                end,
            )

                if split_position != -1:
                    end = split_position

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_index": chunk_index,
                    "source_filename": filename,
                    "page_number": page_number,
                    "text": chunk_text,
                    "character_count": len(chunk_text),
                })

                chunk_index += 1

            if end >= text_length:
                break

            # Move forward while retaining the configured overlap.
            start = end - chunk_overlap

    return chunks
