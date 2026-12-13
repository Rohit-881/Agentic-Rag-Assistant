
import pytest

from app.services.retriever import prepare_chunks_for_retrieval


class MockEmbeddingService:

    def generate_embeddings(self, texts):

        return [
            [0.1] * 384
            for _ in texts
        ]


@pytest.fixture
def embedding_service():
    return MockEmbeddingService()


@pytest.fixture
def sample_chunks():

    return [
        {
            "chunk_index": 0,
            "source_filename": "HR_Policy.pdf",
            "page_number": 1,
            "text": "Employees can take casual leave.",
            "character_count": 33
        },
        {
            "chunk_index": 1,
            "source_filename": "HR_Policy.pdf",
            "page_number": 2,
            "text": "Employees must follow attendance rules.",
            "character_count": 40
        }
    ]


def test_embeddings_are_added_to_chunks(
    sample_chunks,
    embedding_service
):

    result = prepare_chunks_for_retrieval(
        sample_chunks,
        embedding_service
    )

    assert len(result) == 2

    for chunk in result:
        assert "embedding" in chunk


def test_embedding_dimensions_are_correct(
    sample_chunks,
    embedding_service
):

    result = prepare_chunks_for_retrieval(
        sample_chunks,
        embedding_service
    )

    for chunk in result:
        assert len(chunk["embedding"]) == 384


def test_original_metadata_is_preserved(
    sample_chunks,
    embedding_service
):

    result = prepare_chunks_for_retrieval(
        sample_chunks,
        embedding_service
    )

    for original, enriched in zip(sample_chunks, result):

        for key, value in original.items():
            assert enriched[key] == value


def test_empty_chunks_return_empty_list(embedding_service):

    result = prepare_chunks_for_retrieval(
        [],
        embedding_service
    )

    assert result == []


def test_embedding_count_mismatch_raises_error(
    sample_chunks
):

    class IncorrectEmbeddingService:

        def generate_embeddings(self, texts):
            return [[0.1] * 384]

    with pytest.raises(ValueError):
        prepare_chunks_for_retrieval(
            sample_chunks,
            IncorrectEmbeddingService()
        )
