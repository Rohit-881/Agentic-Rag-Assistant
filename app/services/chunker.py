
import re
from typing import Any


HEADING_PATTERN = re.compile(
    r"^\s*\d+(?:\.\d+)*[.)]?\s+\S.*$"
)


def _extract_sections(text: str) -> list[list[str]]:
    """
    Divide page text into sections using numbered headings.

    Each section contains its heading and paragraphs.
    Text before the first heading is treated as a separate section.
    """

    sections = []
    current_section = []
    current_paragraph = []

    def flush_paragraph():
        if current_paragraph:
            paragraph = " ".join(current_paragraph).strip()

            if paragraph:
                current_section.append(paragraph)

            current_paragraph.clear()

    def flush_section():
        flush_paragraph()

        if current_section:
            sections.append(current_section.copy())
            current_section.clear()

    for line in text.splitlines():
        line = line.strip()

        if not line:
            flush_paragraph()
            continue

        if HEADING_PATTERN.match(line):
            flush_section()
            current_section.append(line)
        else:
            current_paragraph.append(line)

    flush_section()

    return sections


def _split_long_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Split oversized text into chunks without intentionally
    breaking words at whitespace boundaries.
    """

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            split_position = text.rfind(
                " ",
                start + max(1, int(chunk_size * 0.8)),
                end,
            )

            if split_position > start:
                end = split_position

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= text_length:
            break

        next_start = max(start + 1, end - chunk_overlap)

        # Move to a word boundary without searching beyond
        # the current chunk's end.
        if chunk_overlap > 0:
            next_space = text.find(
                " ",
                next_start,
                min(end, next_start + 100),
            )

            if next_space != -1:
                next_start = next_space + 1

        start = next_start

    return chunks


def _chunk_section(
    paragraphs: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Keep paragraphs together whenever possible.

    Different sections are never combined into the same chunk.
    """

    chunks = []
    current_text = ""

    for paragraph in paragraphs:

        if len(paragraph) > chunk_size:
            if current_text:
                chunks.append(current_text)
                current_text = ""

            chunks.extend(
                _split_long_text(
                    paragraph,
                    chunk_size,
                    chunk_overlap,
                )
            )
            continue

        candidate = (
            f"{current_text}\n\n{paragraph}"
            if current_text
            else paragraph
        )

        if len(candidate) <= chunk_size:
            current_text = candidate
        else:
            if current_text:
                chunks.append(current_text)

            current_text = paragraph

    if current_text:
        chunks.append(current_text)

    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """
    Split extracted PDF pages into heading-aware,
    paragraph-aware text chunks.

    Each chunk preserves its source filename and page number.
    """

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

        sections = _extract_sections(text.strip())

        for section in sections:
            section_chunks = _chunk_section(
                paragraphs=section,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            for chunk_text in section_chunks:
                chunks.append({
                    "chunk_index": chunk_index,
                    "source_filename": filename,
                    "page_number": page_number,
                    "text": chunk_text,
                    "character_count": len(chunk_text),
                })

                chunk_index += 1

    return chunks
