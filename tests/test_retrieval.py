
import pytest

from app.services.retrieval import retrieve_relevant_chunks


class MockEmbeddingService:

    def generate_embedding(self, text):

        assert isinstance(text, str)

        return [1.0, 0.0, 0.0]


class MockVectorStore:

    def search_by_embedding(self, query_embedding, top_k):

        assert query_embedding == [1.0, 0.0, 0.0]

        return [
            {
                "id": "HR_Policy.pdf:0",
                "text": "Employees can take casual leave.",
                "metadata": {
                    "source_filename": "HR_Policy.pdf",
                    "page_number": 1,
                    "chunk_index": 0
                },
                "distance": 0.1
            }
        ][:top_k]


def test_retrieve_relevant_chunks():

    results = retrieve_relevant_chunks(
        query="How can employees take casual leave?",
        embedding_service=MockEmbeddingService(),
        vector_store=MockVectorStore(),
        top_k=3
    )

    assert len(results) == 1

    assert results[0]["text"] == (
        "Employees can take casual leave."
    )


def test_retrieval_generates_query_embedding():

    embedding_service = MockEmbeddingService()

    vector_store = MockVectorStore()

    results = retrieve_relevant_chunks(
        query="What is the leave policy?",
        embedding_service=embedding_service,
        vector_store=vector_store
    )

    assert len(results) == 1


def test_empty_query_raises_error():

    with pytest.raises(ValueError):

        retrieve_relevant_chunks(
            query=" ",
            embedding_service=MockEmbeddingService(),
            vector_store=MockVectorStore()
        )


def test_invalid_top_k_raises_error():

    with pytest.raises(ValueError):

        retrieve_relevant_chunks(
            query="Leave policy",
            embedding_service=MockEmbeddingService(),
            vector_store=MockVectorStore(),
            top_k=0
        )
