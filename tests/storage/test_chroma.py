from pathlib import Path

from src.storage.chroma import ChromaVectorStore, distance_to_similarity
from src.storage.embedded_chunk import EmbeddedChunk


def test_distance_to_similarity_converts_distance_to_bounded_score() -> None:
    assert distance_to_similarity(0.0) == 1.0
    assert distance_to_similarity(1.0) == 0.5
    assert distance_to_similarity(-1.0) == 1.0


def test_chroma_vector_store_upserts_chunks(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        persist_directory=tmp_path,
        collection_name="test_personal_knowledge",
    )
    chunks = [
        EmbeddedChunk(
            id="chunk-1",
            text="example chunk",
            embedding=[0.1, 0.2, 0.3],
            metadata={"source_file_path": "note.md", "chunk_index": 0},
        )
    ]

    indexed_count = store.upsert_chunks(chunks)

    assert indexed_count == 1
    assert store.collection.count() == 1


def test_chroma_vector_store_finds_existing_source_file_path_hash(
    tmp_path: Path,
) -> None:
    store = ChromaVectorStore(
        persist_directory=tmp_path,
        collection_name="test_personal_knowledge_hash_lookup",
    )
    store.upsert_chunks(
        [
            EmbeddedChunk(
                id="hash-123:0",
                text="example chunk",
                embedding=[0.1, 0.2, 0.3],
                metadata={
                    "source_file_path": "note.md",
                    "file_hash": "hash-123",
                    "chunk_index": 0,
                },
            )
        ]
    )

    assert store.has_source_file_path_hash("note.md", "hash-123") is True
    assert store.has_source_file_path_hash("note.md", "hash-456") is False
    assert store.has_source_file_path_hash("other.md", "hash-123") is False


def test_chroma_vector_store_queries_similar_chunks(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        persist_directory=tmp_path,
        collection_name="test_personal_knowledge_query",
    )
    store.upsert_chunks(
        [
            EmbeddedChunk(
                id="chunk-1",
                text="vector database note",
                embedding=[1.0, 0.0, 0.0],
                metadata={"source_file_path": "vector.md", "chunk_index": 0},
            ),
            EmbeddedChunk(
                id="chunk-2",
                text="unrelated note",
                embedding=[0.0, 1.0, 0.0],
                metadata={"source_file_path": "other.md", "chunk_index": 0},
            ),
        ]
    )

    chunks = store.query_similar([1.0, 0.0, 0.0], top_k=1)

    assert len(chunks) == 1
    assert chunks[0].id == "chunk-1"
    assert chunks[0].text == "vector database note"
    assert chunks[0].metadata["source_file_path"] == "vector.md"
    assert chunks[0].semantic_similarity > 0.0
