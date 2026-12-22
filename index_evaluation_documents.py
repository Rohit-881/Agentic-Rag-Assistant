
from pathlib import Path

from app.services.pdf_loader import extract_pdf_text
from app.services.chunker import chunk_pages
from app.services.embedding import EmbeddingService
from app.services.retriever import prepare_chunks_for_retrieval
from app.services.vector_store import ChromaVectorStore
from app.config import EVALUATION_COLLECTION_NAME


UPLOAD_DIR = Path("data/uploads")

DOCUMENTS = [
    "HR_Policy.pdf",
    "Refund_Policy.pdf",
    "Employee_Handbook.pdf",
]


def main():

    embedding_service = EmbeddingService()

    vector_store = ChromaVectorStore(
        collection_name=EVALUATION_COLLECTION_NAME,
        persist_directory="data/chroma"
    )

    for filename in DOCUMENTS:

        pdf_path = UPLOAD_DIR / filename

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Document not found: {pdf_path}"
            )

        print(f"\nProcessing: {filename}")

        pdf_bytes = pdf_path.read_bytes()

        extracted = extract_pdf_text(
            pdf_bytes=pdf_bytes,
            filename=filename
        )

        chunks = chunk_pages(
    pages=[
        {
            "page_number": page["page_number"],
            "text": page["text"]
        }
        for page in extracted["pages"]
            ],
            filename=filename,
            chunk_size=600,
            chunk_overlap=100
        )

        embedded_chunks = prepare_chunks_for_retrieval(
            chunks=chunks,
            embedding_service=embedding_service
        )

        stored_count = vector_store.replace_document(
            source_filename=filename,
            embedded_chunks=embedded_chunks
        )

        print(f"Stored chunks: {stored_count}")

    print("\nEvaluation indexing completed.")
    print("Collection:", EVALUATION_COLLECTION_NAME)
    print("Total chunks:", vector_store.collection.count())


if __name__ == "__main__":
    main()
