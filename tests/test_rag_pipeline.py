
from unittest.mock import MagicMock

import pytest

from app.services.rag_pipeline import answer_question


@pytest.fixture
def mock_services():
    embedding_service = MagicMock()
    vector_store = MagicMock()
    deepseek_service = MagicMock()

    vector_store.search_by_embedding.return_value = [
        {
            "id": "HR_Policy.pdf:0",
            "text": "Employees receive 12 days of casual leave.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 4,
                "chunk_index": 0,
                "character_count": 48,
            },
            "distance": 0.15,
            "similarity":0.9,
        },
        {
            "id": "HR_Policy.pdf:1",
            "text": "Casual leave must be approved by the manager.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 5,
                "chunk_index": 1,
                "character_count": 48,
            },
            "distance": 0.20,
            "similarity":0.8
        },
    ]

    deepseek_service.generate_answer.return_value = (
        "Employees receive 12 days of casual leave."
    )

    embedding_service.generate_embedding.return_value = [0.1, 0.2, 0.3]

    return embedding_service, vector_store, deepseek_service

    
def test_answer_question_success(mock_services):
    embedding, store, deepseek = mock_services

    result = answer_question(
        question="How many casual leave days are available?",
        embedding_service=embedding,
        vector_store=store,
        deepseek_service=deepseek,
        top_k=3,
    )

    assert result["answer"] == (
        "Employees receive 12 days of casual leave."
    )

    assert result["sources"] == [
        {
            "source_filename": "HR_Policy.pdf",
            "page_number": 4,
        },
        {
            "source_filename": "HR_Policy.pdf",
            "page_number": 5,
        },
    ]

    embedding.generate_embedding.assert_called_once()
    store.search_by_embedding.assert_called_once()
    deepseek.generate_answer.assert_called_once()


def test_answer_question_removes_duplicate_sources(mock_services):
    embedding, store, deepseek = mock_services

    store.search_by_embedding.return_value = [
        {
            "id": "HR_Policy.pdf:0",
            "text": "First relevant chunk.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 4,
            },
            "distance": 0.1,
            "similarity": 0.9,
        },
        {
            "id": "HR_Policy.pdf:1",
            "text": "Second relevant chunk.",
            "metadata": {
                "source_filename": "HR_Policy.pdf",
                "page_number": 4,
            },
            "distance": 0.2,
            "similarity":0.8
        },
    ]

    result = answer_question(
        question="What is the policy?",
        embedding_service=embedding,
        vector_store=store,
        deepseek_service=deepseek,
    )

    assert result["sources"] == [
        {
            "source_filename": "HR_Policy.pdf",
            "page_number": 4,
        }
    ]


def test_answer_question_with_no_retrieved_chunks(mock_services):
    embedding, store, deepseek = mock_services

    store.search_by_embedding.return_value = []

    deepseek.generate_answer.return_value = (
        "I couldn't find that information in the provided documents."
    )

    result = answer_question(
        question="What is the refund policy?",
        embedding_service=embedding,
        vector_store=store,
        deepseek_service=deepseek,
    )

    assert result["sources"] == []
    assert "couldn't find" in result["answer"]

    deepseek.generate_answer.assert_called_once()


def test_answer_question_rejects_empty_question(mock_services):
    embedding, store, deepseek = mock_services

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        answer_question(
            question="   ",
            embedding_service=embedding,
            vector_store=store,
            deepseek_service=deepseek,
        )

    embedding.generate_embedding.assert_not_called()
    store.search_by_embedding.assert_not_called()
    deepseek.generate_answer.assert_not_called()


def test_answer_question_rejects_invalid_top_k(mock_services):
    embedding, store, deepseek = mock_services

    with pytest.raises(
        ValueError,
        match="top_k must be greater than zero",
    ):
        answer_question(
            question="What is the policy?",
            embedding_service=embedding,
            vector_store=store,
            deepseek_service=deepseek,
            top_k=0,
        )

    embedding.generate_embedding.assert_not_called()



def test_answer_question_passes_retrieved_context_to_deepseek(
    mock_services
):
    embedding, store, deepseek = mock_services

    answer_question(
        question="How many casual leave days are available?",
        embedding_service=embedding,
        vector_store=store,
        deepseek_service=deepseek,
        top_k=3,
    )

    call_args = deepseek.generate_answer.call_args

    assert (
        call_args.kwargs["question"]
        == "How many casual leave days are available?"
    )

    context = call_args.kwargs["context"]

    assert "Employees receive 12 days of casual leave." in context
    assert "Casual leave must be approved by the manager." in context
    assert "HR_Policy.pdf" in context
    assert "Page: 4" in context
