
import pytest

from app.services.semantic_search import search_chunks


class MockEmbeddingService:

    def generate_embedding(self, text):
        return [1.0, 0.0, 0.0]

    def calculate_similarity(self, embedding1, embedding2):

        dot_product = sum(
            a * b for a, b in zip(embedding1, embedding2)
        )

        norm1 = sum(a * a for a in embedding1) ** 0.5
        norm2 = sum(b * b for b in embedding2) ** 0.5

        return dot_product / (norm1 * norm2)


@pytest.fixture
def embedding_service():
    return MockEmbeddingService()


@pytest.fixture
def sample_chunks():

    return [
        {
            "chunk_index": 0,
            "text": "Casual leave policy.",
            "page_number": 1,
            "embedding": [1.0, 0.0, 0.0]
        },
        {
            "chunk_index": 1,
            "text": "Salary payment policy.",
            "page_number": 2,
            "embedding": [0.0, 1.0, 0.0]
        },
        {
            "chunk_index": 2,
            "text": "Attendance policy.",
            "page_number": 3,
            "embedding": [0.5, 0.5, 0.0]
        }
    ]


def test_most_relevant_chunk_ranks_first(
    sample_chunks,
    embedding_service
):

    results = search_chunks(
        "How many casual leaves?",
        sample_chunks,
        embedding_service
    )

    assert results[0]["text"] == "Casual leave policy."


def test_results_are_sorted_by_similarity(
    sample_chunks,
    embedding_service
):

    results = search_chunks(
        "Casual leave policy",
        sample_chunks,
        embedding_service
    )

    scores = [
        result["similarity_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_top_k_limits_results(
    sample_chunks,
    embedding_service
):

    results = search_chunks(
        "Casual leave policy",
        sample_chunks,
        embedding_service,
        top_k=2
    )

    assert len(results) == 2


def test_empty_query_raises_error(
    sample_chunks,
    embedding_service
):

    with pytest.raises(ValueError):
        search_chunks(
            "",
            sample_chunks,
            embedding_service
        )


def test_invalid_top_k_raises_error(
    sample_chunks,
    embedding_service
):

    with pytest.raises(ValueError):
        search_chunks(
            "Casual leave",
            sample_chunks,
            embedding_service,
            top_k=0
        )


def test_empty_chunks_return_empty_list(embedding_service):

    results = search_chunks(
        "Casual leave",
        [],
        embedding_service
    )

    assert results == []


def test_missing_embedding_raises_error(embedding_service):

    chunks = [
        {
            "chunk_index": 0,
            "text": "Casual leave policy."
        }
    ]

    with pytest.raises(ValueError):
        search_chunks(
            "Casual leave",
            chunks,
            embedding_service
        )
