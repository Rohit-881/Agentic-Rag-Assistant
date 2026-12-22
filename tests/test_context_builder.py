
from app.services.context_builder import build_context


def test_build_context_with_multiple_chunks():

    chunks = [
        {
            "text": "Employees can take casual leave.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 1,
                "chunk_index": 0
            }
        },
        {
            "text": "Leave requests require manager approval.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 2,
                "chunk_index": 1
            }
        }
    ]

    context = build_context(chunks)

    assert "Employees can take casual leave." in context

    assert "Leave requests require manager approval." in context

    assert "HR_Policy.pdf" in context

    assert "Page: 1" in context

    assert "Page: 2" in context


def test_build_context_with_empty_chunks():

    context = build_context([])

    assert context == ""


def test_build_context_skips_empty_text():

    chunks = [
        {
            "text": "",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 1,
                "chunk_index": 0
            }
        },
        {
            "text": "Employees can take casual leave.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 2,
                "chunk_index": 1
            }
        }
    ]

    context = build_context(chunks)

    assert "Employees can take casual leave." in context

    assert "[Context 1]" in context

    assert "[Context 2]" not in context


def test_build_context_preserves_source_information():

    chunks = [
        {
            "text": "Attendance must be recorded daily.",
            "metadata": {
                "source_filename": "Attendance.pdf",
                "page_number": 5,
                "chunk_index": 3
            }
        }
    ]

    context = build_context(chunks)

    assert "Source: Attendance.pdf" in context

    assert "Page: 5" in context

    assert "Chunk: 3" in context



def test_build_context_skips_whitespace_only_text():
    chunks = [
        {
            "text": "   \n ",
            "metadata": {}
        },
        {
            "text": "Valid document content.",
            "metadata": {}
        }
    ]

    context = build_context(chunks)

    assert "Valid document content." in context
    assert "[Context 1]" in context
    assert "[Context 2]" not in context


def test_build_context_handles_missing_metadata():
    chunks = [
        {
            "text": "Some document content."
        }
    ]

    context = build_context(chunks)

    assert "Some document content." in context
    assert "Source: Unknown source" in context
    assert "Page: Unknown page" in context


def test_build_context_handles_invalid_metadata():
    chunks = [
        {
            "text": "Some document content.",
            "metadata": None
        }
    ]

    context = build_context(chunks)

    assert "Some document content." in context
    assert "Source: Unknown source" in context
