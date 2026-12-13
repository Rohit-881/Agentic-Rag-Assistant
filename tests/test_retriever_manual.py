
from app.services.chunker import chunk_pages
from app.services.embedding import EmbeddingService
from app.services.retriever import prepare_chunks_for_retrieval


pages = [
    {
        "page_number": 1,
        "text": (
            "Employees are allowed to take casual leave. "
            "Employees must follow attendance rules."
        )
    },
    {
        "page_number": 2,
        "text": (
            "Salary is paid every month to employees."
        )
    }
]

# Generate text chunks
chunks = chunk_pages(
    pages=pages,
    filename="HR_Policy.pdf",
    chunk_size=1000,
    chunk_overlap=200
)

# Initialize embedding service
embedding_service = EmbeddingService()

# Attach embeddings to chunks
enriched_chunks = prepare_chunks_for_retrieval(
    chunks,
    embedding_service
)

print("Total chunks:", len(enriched_chunks))

for chunk in enriched_chunks:

    print("\nChunk index:", chunk["chunk_index"])
    print("Filename:", chunk["source_filename"])
    print("Page number:", chunk["page_number"])
    print("Text:", chunk["text"])
    print("Embedding dimensions:", len(chunk["embedding"]))
