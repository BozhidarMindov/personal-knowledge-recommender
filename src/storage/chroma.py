"""ChromaDB storage adapter."""

from pathlib import Path

import chromadb

from src.recommendation.retrieval import RetrievedChunk
from src.storage.embedded_chunk import EmbeddedChunk


class ChromaVectorStore:
    """ChromaDB-backed vector storage."""

    def __init__(
        self,
        persist_directory: Path | str = "chroma_db",
        collection_name: str = "personal_knowledge",
    ) -> None:
        """Initialize a persistent ChromaDB collection.

        Args:
            persist_directory: Directory where ChromaDB stores local state.
            collection_name: ChromaDB collection name to create or reuse.
        """
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def upsert_chunks(self, chunks: list[EmbeddedChunk]) -> int:
        """Insert or update embedded chunks in ChromaDB.

        Args:
            chunks: Embedded chunks to store.

        Returns:
            Number of chunks upserted.
        """
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=[chunk.embedding for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )
        return len(chunks)

    def has_source_file_path_hash(
        self,
        source_file_path: str,
        file_hash: str,
    ) -> bool:
        """Return whether chunks for a source file hash already exist.

        Args:
            source_file_path: Absolute source file path stored in chunk metadata.
            file_hash: SHA-256 hash stored in chunk metadata.

        Returns:
            Whether at least one chunk exists for the source file and hash.
        """
        results = self.collection.get(
            where={
                "$and": [
                    {"source_file_path": source_file_path},
                    {"file_hash": file_hash},
                ]
            },
            limit=1,
        )
        return bool(results["ids"])

    def query_similar(
        self,
        embedding: list[float],
        top_k: int = 5,
        similarity_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Query ChromaDB for chunks similar to an embedding.

        Args:
            embedding: Query embedding vector.
            top_k: Maximum number of chunks to return.
            similarity_threshold: Optional minimum semantic similarity.

        Returns:
            Retrieved chunks ordered by vector similarity.
        """
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = [
            RetrievedChunk(
                id=chunk_id,
                text=document,
                metadata=metadata,
                semantic_similarity=distance_to_similarity(distance),
            )
            for chunk_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
                strict=True,
            )
        ]
        if similarity_threshold is None:
            return chunks
        return [
            chunk
            for chunk in chunks
            if chunk.semantic_similarity >= similarity_threshold
        ]


def distance_to_similarity(distance: float) -> float:
    """Convert a ChromaDB distance into a bounded similarity score.

    Args:
        distance: ChromaDB distance value, where lower values are more similar.

    Returns:
        Similarity score in the range `(0.0, 1.0]`, where higher values are
        more similar. Negative distances are treated as exact matches.
    """
    return 1.0 / (1.0 + max(distance, 0.0))
