
# import fitz
import pymupdf
import pytest


from fastapi.testclient import TestClient
from app.services.vector_store import ChromaVectorStore

from app.main import app
from app.config import MAX_UPLOAD_SIZE_BYTES

from app.services.pdf_loader import (
    extract_pdf_text,
    clean_text,
    InvalidPDFError,
    EncryptedPDFError
)

import app.api.routes as document_routes
from app.services.retriever import prepare_chunks_for_retrieval

client = TestClient(app)

@pytest.fixture
def isolated_vector_store(tmp_path, monkeypatch):

    test_store = ChromaVectorStore(
        collection_name="pdf_upload_test",
        persist_directory=str(tmp_path / "chroma")
    )

    monkeypatch.setattr(
        document_routes,
        "vector_store",
        test_store
    )

    return test_store

# --------------------------------------------------
# HELPER: CREATE PDF IN MEMORY
# --------------------------------------------------

def create_pdf(page_texts):

    doc = pymupdf.open()

    for text in page_texts:

        page = doc.new_page()

        if text:
            page.insert_text(
                (72, 72),
                text
            )

    pdf_bytes = doc.tobytes()

    doc.close()

    return pdf_bytes


# --------------------------------------------------
# HELPER: CREATE ENCRYPTED PDF
# --------------------------------------------------

def create_encrypted_pdf():

    doc = pymupdf.open()

    page = doc.new_page()

    page.insert_text(
        (72, 72),
        "Confidential document"
    )

    pdf_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123"
    )

    doc.close()

    return pdf_bytes


# --------------------------------------------------
# DAY 1: BASIC APPLICATION TESTS
# --------------------------------------------------

def test_homepage():

    response = client.get("/")

    assert response.status_code == 200


def test_health():

    response = client.get("/api/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


# --------------------------------------------------
# PDF LOADER TESTS
# --------------------------------------------------

def test_valid_pdf_extraction():

    pdf_bytes = create_pdf([
        "Employee Leave Policy"
    ])

    result = extract_pdf_text(
        pdf_bytes,
        "HR_Policy.pdf"
    )

    assert result["filename"] == "HR_Policy.pdf"

    assert result["total_pages"] == 1

    assert "Employee Leave Policy" in result["pages"][0]["text"]


def test_multi_page_pdf():

    pdf_bytes = create_pdf([
        "First page content",
        "Second page content",
        "Third page content"
    ])

    result = extract_pdf_text(
        pdf_bytes,
        "test.pdf"
    )

    assert result["total_pages"] == 3

    assert result["pages"][0]["page_number"] == 1

    assert result["pages"][1]["page_number"] == 2

    assert result["pages"][2]["page_number"] == 3


def test_character_count():

    pdf_bytes = create_pdf([
        "Hello",
        "World"
    ])

    result = extract_pdf_text(
        pdf_bytes,
        "test.pdf"
    )

    expected = sum(
        len(page["text"])
        for page in result["pages"]
    )

    assert result["total_characters"] == expected


def test_pdf_with_no_extractable_text():

    pdf_bytes = create_pdf([
        "",
        "This page contains text",
        ""
    ])

    result = extract_pdf_text(
        pdf_bytes,
        "blank_pages.pdf"
    )

    assert result["pages_without_text"] == [1, 3]


def test_invalid_pdf():

    with pytest.raises(InvalidPDFError):

        extract_pdf_text(
            b"not a valid pdf",
            "invalid.pdf"
        )


def test_empty_bytes():

    with pytest.raises(InvalidPDFError):

        extract_pdf_text(
            b"",
            "empty.pdf"
        )


def test_encrypted_pdf():

    pdf_bytes = create_encrypted_pdf()

    with pytest.raises(EncryptedPDFError):

        extract_pdf_text(
            pdf_bytes,
            "encrypted.pdf"
        )


def test_clean_text():

    text = "Hello     World\n\n\nPython"

    result = clean_text(text)

    assert result == "Hello World\n\nPython"


# --------------------------------------------------
# PDF UPLOAD API TESTS
# --------------------------------------------------


def test_pdf_upload_success(isolated_vector_store):

    pdf_bytes = create_pdf([
        "First page",
        "Second page"
    ])

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "test.pdf",
                pdf_bytes,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    # Verify basic PDF information
    assert data["total_pages"] == 2
    assert data["filename"] == "test.pdf"

    # Verify extracted pages
    assert len(data["pages"]) == 2

    # Verify chunks are returned
    assert "chunks" in data
    assert len(data["chunks"]) >= 2

    # Verify first chunk metadata
    first_chunk = data["chunks"][0]

    assert first_chunk["chunk_index"] == 0
    assert first_chunk["source_filename"] == "test.pdf"
    assert first_chunk["page_number"] == 1

    # Verify chunk text and character count
    assert first_chunk["text"].strip() != ""
    assert first_chunk["character_count"] == len(
        first_chunk["text"]
    )



def test_pdf_upload_generates_embeddings(monkeypatch,isolated_vector_store):

    pdf_bytes = create_pdf([
        "Employees can take casual leave.",
        "Annual leave is available to employees."
    ])

    captured = {}

    # Mock embedding generation to avoid loading the real model.
    def fake_generate_embeddings(texts, batch_size=32):

        captured["texts"] = texts

        return [
            [0.01] * 384
            for _ in texts
        ]

    monkeypatch.setattr(
        document_routes.embedding_service,
        "generate_embeddings",
        fake_generate_embeddings
    )

    # Capture the actual retrieval-preparation output.
    original_prepare = prepare_chunks_for_retrieval

    def capture_prepared_chunks(chunks, embedding_service):

        enriched_chunks = original_prepare(
            chunks,
            embedding_service
        )

        captured["embedded_chunks"] = enriched_chunks

        return enriched_chunks

    monkeypatch.setattr(
        document_routes,
        "prepare_chunks_for_retrieval",
        capture_prepared_chunks
    )

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "HR_Policy.pdf",
                pdf_bytes,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    # Verify embedding generation was triggered.
    assert "texts" in captured

    # Verify embeddings were attached to every chunk.
    embedded_chunks = captured["embedded_chunks"]

    assert len(embedded_chunks) == len(data["chunks"])

    for chunk in embedded_chunks:
        assert "embedding" in chunk
        assert len(chunk["embedding"]) == 384

    # Verify API response does not expose embeddings.
    for chunk in data["chunks"]:
        assert "embedding" not in chunk


    # Verify chunks were actually stored in ChromaDB.
    assert isolated_vector_store.collection.count() == len(
        embedded_chunks
    )

    stored_data = isolated_vector_store.collection.get(
        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    assert len(stored_data["ids"]) == len(embedded_chunks)

    # Verify stored embeddings.
    for embedding in stored_data["embeddings"]:
        assert len(embedding) == 384

    # Verify stored document metadata.
    for metadata in stored_data["metadatas"]:
        assert metadata["source_filename"] == "HR_Policy.pdf"

    print("PDF chunks successfully stored in ChromaDB!")


def test_wrong_file_extension():

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "test.txt",
                b"Some text",
                "text/plain"
            )
        }
    )

    assert response.status_code == 415


def test_invalid_pdf_signature():

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "fake.pdf",
                b"This is not a PDF",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 415


def test_oversized_file():

    large_content = (
        b"%PDF-" +
        b"A" * MAX_UPLOAD_SIZE_BYTES
    )

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "large.pdf",
                large_content,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 413


def test_encrypted_pdf_upload():

    pdf_bytes = create_encrypted_pdf()

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "encrypted.pdf",
                pdf_bytes,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 422

def test_corrupted_pdf_with_pdf_header():

    corrupted_content = b"%PDF-1.7\nThis is corrupted content"

    response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "corrupted.pdf",
                corrupted_content,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400


def test_pdf_upload_replaces_old_document(
    monkeypatch,
    isolated_vector_store
):

    def fake_generate_embeddings(texts, batch_size=32):
        return [[0.01] * 384 for _ in texts]

    monkeypatch.setattr(
        document_routes.embedding_service,
        "generate_embeddings",
        fake_generate_embeddings
    )

    # First upload: three pages.
    first_pdf = create_pdf([
        "First policy page",
        "Second policy page",
        "Third policy page"
    ])

    first_response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "Replacement_Test.pdf",
                first_pdf,
                "application/pdf"
            )
        }
    )

    assert first_response.status_code == 200

    first_count = isolated_vector_store.collection.count()

    assert first_count >= 3

    # Second upload: one page, same filename.
    second_pdf = create_pdf([
        "Updated policy page"
    ])

    second_response = client.post(
        "/api/documents/extract",
        files={
            "file": (
                "Replacement_Test.pdf",
                second_pdf,
                "application/pdf"
            )
        }
    )

    assert second_response.status_code == 200

    second_count = isolated_vector_store.collection.count()

    assert second_count == 1

    stored = isolated_vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    assert stored["documents"] == ["Updated policy page"]

    assert stored["metadatas"][0]["source_filename"] == (
        "Replacement_Test.pdf"
    )
