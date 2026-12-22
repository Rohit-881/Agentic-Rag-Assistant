
from app.services.embedding import EmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.retrieval import retrieve_relevant_chunks
from app.config import EVALUATION_COLLECTION_NAME


embedding_service = EmbeddingService()
vector_store = ChromaVectorStore(
    collection_name=EVALUATION_COLLECTION_NAME
)

questions = [
    "How many casual leave days are available?",
    "What is the sick leave policy?",
    "What are the employee attendance rules?",
    "What is the refund eligibility policy?",
    "How long does a refund take?",
    "What are the company working hours?",
    "What is the workplace conduct policy?",
    "Who won the Cricket World Cup?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    results = retrieve_relevant_chunks(
        query=question,
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=3,
        similarity_threshold=0.30
    )

    if not results:
        print("No relevant chunks found.")
        continue

    for index, chunk in enumerate(results, start=1):

        metadata = chunk["metadata"]

        print(f"\nResult {index}")
        print("Source:", metadata["source_filename"])
        print("Page:", metadata["page_number"])
        print("Similarity:", round(chunk["similarity"], 4))
        print("Chunk index:", metadata["chunk_index"])
        print("Text:", chunk["text"])
