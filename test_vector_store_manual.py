
# from app.services.vector_store import ChromaVectorStore
# from app.services.embedding import EmbeddingService

# embedding_service = EmbeddingService()

# vector_store = ChromaVectorStore()

# sample_texts = [
#     "Employees can take casual leave according to company policy.",
#     "Employees must follow attendance and punctuality rules.",
#     "The company provides annual salary increments."
# ]

# embeddings = embedding_service.generate_embeddings(sample_texts)

# sample_chunks = []

# for index, text in enumerate(sample_texts):

#     sample_chunks.append({
#         "chunk_index": index,
#         "source_filename": "HR_Policy.pdf",
#         "page_number": index + 1,
#         "text": text,
#         "character_count": len(text),
#         "embedding": embeddings[index]
#     })

# stored_count = vector_store.store_chunks(sample_chunks)

# print("Stored chunks:", stored_count)

# query = "How can employees take casual leave?"

# query_embedding = embedding_service.generate_embedding(query)

# results = vector_store.search_by_embedding(
#     query_embedding=query_embedding,
#     top_k=3
# )

# print("\nSearch results:")

# for result in results:

#     print("\nID:", result["id"])
#     print("Text:", result["text"])
#     print("Distance:", result["distance"])
#     print("Metadata:", result["metadata"])


from app.services.vector_store import ChromaVectorStore

# Create a fresh database client
vector_store = ChromaVectorStore()

print("Collection:", vector_store.collection.name)

print("Total stored records:", vector_store.collection.count())

results = vector_store.collection.get(
    ids=["HR_Policy.pdf:0"],
    include=["documents", "metadatas"]
)

print("\nRetrieved document:")

print(results["documents"][0])

print("\nRetrieved metadata:")

print(results["metadatas"][0])