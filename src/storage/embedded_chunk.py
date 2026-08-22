"""Embedded chunk value object."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk ready to be stored in a vector database.

    Attributes:
        id: Stable chunk identifier.
        text: Source text represented by the embedding.
        embedding: Vector representation of the chunk text.
        metadata: Retrieval and provenance metadata for the chunk.
    """

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, str | int | float | bool]
