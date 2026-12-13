
from app.services.chunker import chunk_pages
from app.services.embedding import EmbeddingService
from app.services.retriever import prepare_chunks_for_retrieval
from app.services.semantic_search import search_chunks


pages = [
    {
        "page_number": 1,
        "text": (
            "Employees receive 12 days of casual leave annually. "
            "Employees must follow attendance rules."
        )
    },
    {
        "page_number": 2,
        "text": (
            "Salary is credited to employee bank accounts every month."
        )
    },
    {
        "page_number": 3,
        "text": (
            "Employees can apply for medical leave "
            "when they are unwell."
        )
    }
]

# Step 1: Generate document chunks
chunks = chunk_pages(
    pages=pages,
    filename="HR_Policy.pdf",
    chunk_size=1000,
    chunk_overlap=200
)

# Step 2: Generate embeddings for document chunks
embedding_service = EmbeddingService()

enriched_chunks = prepare_chunks_for_retrieval(
    chunks,
    embedding_service
)

# Step 3: Search using a natural-language query
query = "How many casual holidays can an employee take?"

results = search_chunks(
    query=query,
    chunks=enriched_chunks,
    embedding_service=embedding_service,
    top_k=3
)

# Step 4: Display ranked results
print("\nSearch query:", query)
print("\nRetrieved results:")

for index, result in enumerate(results, start=1):

    print(f"\nRank: {index}")
    print("Page:", result["page_number"])
    print("Text:", result["text"])
    print("Similarity:", round(result["similarity_score"], 4))
