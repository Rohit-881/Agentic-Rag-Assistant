from pathlib import Path
from typing import Any

import chromadb


class ChromaVectorStore:

    def __init__(
        self,
        collection_name: str = "knowledge_chunks",
        persist_directory: str = "data/chroma"
    ):

        self.persist_directory = Path(persist_directory)

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None
        )

    def store_chunks(
        self,
        embedded_chunks: list[dict[str, Any]]
    ) -> int:

        if not embedded_chunks:
            return 0

        ids = []
        documents = []
        embeddings = []
        metadatas = []

        for chunk in embedded_chunks:

            if "embedding" not in chunk:
                raise ValueError(
                    "Every chunk must contain an embedding."
                )

            embedding = chunk["embedding"]

            if not embedding:
                raise ValueError(
                    "Chunk embedding cannot be empty."
                )

            chunk_id = (
                f"{chunk['source_filename']}:"
                f"{chunk['chunk_index']}"
            )

            ids.append(chunk_id)
            documents.append(chunk["text"])
            embeddings.append(embedding)

            metadatas.append({
                "source_filename": chunk["source_filename"],
                "chunk_index": chunk["chunk_index"],
                "page_number": chunk["page_number"],
                "character_count": chunk["character_count"]
            })

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(ids)


    def replace_document(
        self,
        source_filename: str,
        embedded_chunks: list[dict[str, Any]]
    ) -> int:

        if not source_filename or not source_filename.strip():
            raise ValueError("Source filename cannot be empty.")

        # Validate that every chunk belongs to this document.
        for chunk in embedded_chunks:

            if chunk.get("source_filename") != source_filename:
                raise ValueError(
                    "All chunks must belong to the specified document."
                )

        # Store the new chunks first.
        stored_count = self.store_chunks(embedded_chunks)

        # Remove old chunks whose indexes are no longer present.
        if embedded_chunks:

            max_chunk_index = max(
                chunk["chunk_index"]
                for chunk in embedded_chunks
            )

            self.collection.delete(
                where={
                    "$and": [
                        {"source_filename": source_filename},
                        {"chunk_index": {"$gt": max_chunk_index}}
                    ]
                }
            )

        else:
            # The revised document contains no chunks.
            self.collection.delete(
                where={"source_filename": source_filename}
            )

        return stored_count

     
    def search_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 3
        ) -> list[dict[str, Any]]:

        if not query_embedding:
          raise ValueError("Query embedding cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        total_records = self.collection.count()

        if total_records == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_records),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
            )

        search_results = []

        for index, chunk_id in enumerate(results["ids"][0]):

            distance = results["distances"][0][index]

            # ChromaDB collection uses cosine distance.
            similarity = 1.0 - distance

            search_results.append({
                "id": chunk_id,
                "text": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": distance,
                "similarity": similarity
            })

        return search_results