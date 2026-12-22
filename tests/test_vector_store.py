
import pytest

from app.services.vector_store import ChromaVectorStore


@pytest.fixture
def vector_store(tmp_path):

    return ChromaVectorStore(
        collection_name="test_chunks",
        persist_directory=str(tmp_path / "chroma")
    )


def create_sample_chunks():

    return [
        {
            "chunk_index": 0,
            "source_filename": "HR_Policy.pdf",
            "page_number": 1,
            "text": "Employees can take casual leave.",
            "character_count": 33,
            "embedding": [1.0, 0.0, 0.0]
        },
        {
            "chunk_index": 1,
            "source_filename": "HR_Policy.pdf",
            "page_number": 2,
            "text": "Employees must follow attendance rules.",
            "character_count": 39,
            "embedding": [0.0, 1.0, 0.0]
        },
        {
            "chunk_index": 2,
            "source_filename": "HR_Policy.pdf",
            "page_number": 3,
            "text": "The company provides salary increments.",
            "character_count": 40,
            "embedding": [0.0, 0.0, 1.0]
        }
    ]


def test_collection_initialization(vector_store):

    assert vector_store.collection.name == "test_chunks"
    assert vector_store.collection.count() == 0


def test_store_chunks(vector_store):

    chunks = create_sample_chunks()

    stored_count = vector_store.store_chunks(chunks)

    assert stored_count == 3
    assert vector_store.collection.count() == 3


def test_store_empty_chunks(vector_store):

    stored_count = vector_store.store_chunks([])

    assert stored_count == 0
    assert vector_store.collection.count() == 0


def test_store_chunks_without_embedding(vector_store):

    chunks = create_sample_chunks()

    del chunks[0]["embedding"]

    with pytest.raises(ValueError):

        vector_store.store_chunks(chunks)


def test_upsert_updates_existing_chunks(vector_store):

    chunks = create_sample_chunks()

    vector_store.store_chunks(chunks)

    updated_chunks = [
        {
            **chunks[0],
            "text": "Updated casual leave policy."
        }
    ]

    vector_store.store_chunks(updated_chunks)

    assert vector_store.collection.count() == 3

    result = vector_store.collection.get(
        ids=["HR_Policy.pdf:0"],
        include=["documents"]
    )

    assert result["documents"][0] == (
        "Updated casual leave policy."
    )


def test_search_returns_most_relevant_chunk(vector_store):

    chunks = create_sample_chunks()

    vector_store.store_chunks(chunks)

    results = vector_store.search_by_embedding(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=3
    )

    assert len(results) == 3

    assert results[0]["text"] == (
        "Employees can take casual leave."
    )

    assert results[0]["distance"] < results[1]["distance"]


def test_search_respects_top_k(vector_store):

    vector_store.store_chunks(create_sample_chunks())

    results = vector_store.search_by_embedding(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=2
    )

    assert len(results) == 2


def test_search_empty_query_embedding(vector_store):

    with pytest.raises(ValueError):

        vector_store.search_by_embedding(
            query_embedding=[]
        )


def test_search_invalid_top_k(vector_store):

    with pytest.raises(ValueError):

        vector_store.search_by_embedding(
            query_embedding=[1.0, 0.0, 0.0],
            top_k=0
        )


def test_search_empty_collection(vector_store):

    results = vector_store.search_by_embedding(
        query_embedding=[1.0, 0.0, 0.0]
    )

    assert results == []


def test_search_returns_metadata(vector_store):

    vector_store.store_chunks(create_sample_chunks())

    results = vector_store.search_by_embedding(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    metadata = results[0]["metadata"]

    assert metadata["source_filename"] == "HR_Policy.pdf"
    assert metadata["page_number"] == 1
    assert metadata["chunk_index"] == 0


def test_data_persists_after_client_restart(tmp_path):

    database_path = str(tmp_path / "persistent_chroma")

    first_store = ChromaVectorStore(
        collection_name="persistence_test",
        persist_directory=database_path
    )

    first_store.store_chunks(create_sample_chunks())

    assert first_store.collection.count() == 3

    # Create a new client using the same database directory.
    second_store = ChromaVectorStore(
        collection_name="persistence_test",
        persist_directory=database_path
    )

    assert second_store.collection.count() == 3

    result = second_store.collection.get(
        ids=["HR_Policy.pdf:0"],
        include=["documents"]
    )

    assert result["documents"][0] == (
        "Employees can take casual leave."
    )


def test_replace_document_removes_old_chunks(vector_store):

    old_chunks = create_sample_chunks()

    # Store three old chunks.
    vector_store.store_chunks(old_chunks)

    # Replace with only the first chunk.
    new_chunks = [
        {
            **old_chunks[0],
            "text": "Updated casual leave policy."
        }
    ]

    stored_count = vector_store.replace_document(
        source_filename="HR_Policy.pdf",
        embedded_chunks=new_chunks
    )

    assert stored_count == 1
    assert vector_store.collection.count() == 1

    result = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    assert result["documents"] == [
        "Updated casual leave policy."
    ]


def test_replace_document_with_empty_chunks(vector_store):

    vector_store.store_chunks(create_sample_chunks())

    stored_count = vector_store.replace_document(
        source_filename="HR_Policy.pdf",
        embedded_chunks=[]
    )

    assert stored_count == 0
    assert vector_store.collection.count() == 0


def test_replace_document_rejects_wrong_filename(vector_store):

    chunks = create_sample_chunks()

    with pytest.raises(ValueError):

        vector_store.replace_document(
            source_filename="Finance_Policy.pdf",
            embedded_chunks=chunks
        )

    assert vector_store.collection.count() == 0



def test_search_returns_similarity_score(vector_store):
    vector_store.store_chunks([
        {
            "source_filename": "test.pdf",
            "chunk_index": 0,
            "page_number": 1,
            "character_count": 10,
            "text": "Test document content",
            "embedding": [1.0, 0.0, 0.0]
        }
    ])

    results = vector_store.search_by_embedding(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    assert len(results) == 1
    assert "similarity" in results[0]
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_similarity_is_calculated_from_cosine_distance(vector_store):
    vector_store.store_chunks([
        {
            "source_filename": "test.pdf",
            "chunk_index": 0,
            "page_number": 1,
            "character_count": 10,
            "text": "Test document content",
            "embedding": [1.0, 0.0, 0.0]
        }
    ])

    results = vector_store.search_by_embedding(
        query_embedding=[0.0, 1.0, 0.0],
        top_k=1
    )

    assert results[0]["distance"] == pytest.approx(1.0)
    assert results[0]["similarity"] == pytest.approx(0.0)