
import pytest

from app.services.chunker import chunk_pages


def test_short_text_creates_one_chunk():
    pages = [
        {
            "page_number": 1,
            "text": "Employees receive 20 days of annual leave."
        }
    ]

    chunks = chunk_pages(
        pages,
        filename="employee_handbook.pdf"
    )

    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["text"] == pages[0]["text"]


def test_long_text_creates_multiple_chunks():
    pages = [
        {
            "page_number": 1,
            "text": "word " * 500
        }
    ]

    chunks = chunk_pages(
        pages,
        filename="employee_handbook.pdf",
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert len(chunks) > 1
    assert all(
        chunk["character_count"] <= 1000
        for chunk in chunks
    )


def test_chunk_metadata_is_preserved():
    pages = [
        {
            "page_number": 3,
            "text": "Company leave policy information."
        }
    ]

    chunks = chunk_pages(
        pages,
        filename="policy.pdf"
    )

    assert chunks[0]["source_filename"] == "policy.pdf"
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["character_count"] == len(
        chunks[0]["text"]
    )


def test_empty_pages_are_skipped():
    pages = [
        {"page_number": 1, "text": ""},
        {"page_number": 2, "text": "   "},
        {"page_number": 3, "text": "Valid page content."}
    ]

    chunks = chunk_pages(
        pages,
        filename="policy.pdf"
    )

    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 3



def test_chunk_overlap_preserves_context():
    pages = [
        {
            "page_number": 1,
            "text": "A" * 2000
        }
    ]

    chunks = chunk_pages(
        pages,
        filename="policy.pdf",
        chunk_size=1000,
        chunk_overlap=200,
    )

    # 2000 characters with 1000 chunk size
    # and 200 overlap produces 3 chunks.
    assert len(chunks) == 3

    # Verify that the overlapping text is preserved.
    assert chunks[0]["text"][-200:] == chunks[1]["text"][:200]

    assert chunks[1]["text"][-200:] == chunks[2]["text"][:200]



def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages(
            [],
            filename="policy.pdf",
            chunk_size=0
        )


def test_overlap_cannot_be_negative():
    with pytest.raises(ValueError):
        chunk_pages(
            [],
            filename="policy.pdf",
            chunk_overlap=-1
        )


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages(
            [],
            filename="policy.pdf",
            chunk_size=100,
            chunk_overlap=100
        )


def test_chunks_start_at_word_boundaries():

    text = "employee policies are important for everyone. " * 30

    chunks = chunk_pages(
        [{"page_number": 1, "text": text}],
        filename="policy.pdf",
        chunk_size=100,
        chunk_overlap=30
    )

    for chunk in chunks[1:]:
        assert not chunk["text"][0].isspace()
        assert chunk["text"] in text


def test_overlap_search_does_not_cross_chunk_end():

    text = "word " * 100

    chunks = chunk_pages(
        [{"page_number": 1, "text": text}],
        filename="policy.pdf",
        chunk_size=100,
        chunk_overlap=30
    )

    assert len(chunks) > 1

    # The next chunk must retain content from the previous chunk.
    assert chunks[0]["text"][-20:] in chunks[1]["text"]


def test_chunking_preserves_all_source_content():

    text = "alpha beta gamma delta epsilon " * 20

    chunks = chunk_pages(
        [{"page_number": 1, "text": text}],
        filename="policy.pdf",
        chunk_size=100,
        chunk_overlap=30
    )

    combined_text = " ".join(
        chunk["text"] for chunk in chunks
    )

    for word in text.split():
        assert word in combined_text


