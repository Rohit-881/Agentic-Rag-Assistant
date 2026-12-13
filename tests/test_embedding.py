
import numpy as np
import pytest

from app.services.embedding import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


def test_embedding_dimensions(embedding_service):

    text = "Employees are allowed to take casual leave."

    embedding = embedding_service.generate_embedding(text)

    assert len(embedding) == 384


def test_empty_text_raises_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.generate_embedding("")


def test_whitespace_text_raises_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.generate_embedding("   ")


def test_related_sentences_have_higher_similarity(embedding_service):

    text1 = "Employees are allowed to take casual leave."
    text2 = "Staff members can take annual casual holidays."
    text3 = "The weather is very cold today."

    embedding1 = embedding_service.generate_embedding(text1)
    embedding2 = embedding_service.generate_embedding(text2)
    embedding3 = embedding_service.generate_embedding(text3)

    related_similarity = embedding_service.calculate_similarity(
        embedding1, embedding2
    )

    unrelated_similarity = embedding_service.calculate_similarity(
        embedding1, embedding3
    )

    assert related_similarity > unrelated_similarity


def test_empty_embeddings_raise_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.calculate_similarity([], [])


def test_different_dimensions_raise_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.calculate_similarity(
            [0.1, 0.2, 0.3],
            [0.1, 0.2]
        )


def test_zero_vectors_raise_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.calculate_similarity(
            [0.0, 0.0, 0.0],
            [0.1, 0.2, 0.3]
        )


def test_non_finite_values_raise_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.calculate_similarity(
            [0.1, float("nan")],
            [0.2, 0.3]
        )



def test_batch_embedding_count(embedding_service):

    texts = [
        "Employees can take casual leave.",
        "Employees must follow attendance rules.",
        "Salary is paid every month."
    ]

    embeddings = embedding_service.generate_embeddings(texts)

    assert len(embeddings) == 3


def test_batch_embedding_dimensions(embedding_service):

    texts = [
        "First document chunk.",
        "Second document chunk."
    ]

    embeddings = embedding_service.generate_embeddings(texts)

    assert all(len(vector) == 384 for vector in embeddings)


def test_batch_embeddings_are_normalized(embedding_service):

    texts = [
        "Employee leave policy.",
        "Employee salary policy."
    ]

    embeddings = embedding_service.generate_embeddings(texts)

    for vector in embeddings:
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_empty_batch_raises_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.generate_embeddings([])


def test_empty_text_inside_batch_raises_error(embedding_service):

    texts = [
        "Employee leave policy.",
        "   "
    ]

    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(texts)


def test_invalid_batch_size_raises_error(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(
            ["Employee leave policy."],
            batch_size=0
        )
