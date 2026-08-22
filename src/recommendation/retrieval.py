"""Semantic retrieval for recommendation candidates."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by semantic retrieval.

    Attributes:
        id: Stable chunk identifier.
        text: Retrieved chunk text.
        metadata: Source and chunk metadata.
        semantic_similarity: Similarity between the query and chunk.
    """

    id: str
    text: str
    metadata: dict[str, str | int | float | bool]
    semantic_similarity: float


def retrieve_relevant_chunks(
    query: str,
    embedding_service: Any,
    vector_store: Any,
    top_k: int = 5,
    similarity_threshold: float | None = None,
) -> list[RetrievedChunk]:
    """Retrieve chunks that are semantically relevant to a query.

    Args:
        query: User query or conversation context to retrieve against.
        embedding_service: Service with an `embed_texts` method.
        vector_store: Store with a `query_similar` method.
        top_k: Maximum number of chunks to return.
        similarity_threshold: Optional minimum semantic similarity.

    Returns:
        Retrieved chunks ordered by the vector store.
    """
    query_embedding = embedding_service.embed_texts([query])[0]
    return vector_store.query_similar(
        query_embedding,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
