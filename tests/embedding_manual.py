from app.services.embedding import EmbeddingService

service = EmbeddingService()

texts = [
    "Employees are allowed to take casual leave.",
    "Staff members can take annual casual holidays.",
    "Employees must follow attendance rules."
]

embeddings = service.generate_embeddings(texts)

print("Number of input texts:", len(texts))
print("Number of generated vectors:", len(embeddings))
print("Dimensions of first vector:", len(embeddings[0]))
print("First 5 values:", embeddings[0][:5])