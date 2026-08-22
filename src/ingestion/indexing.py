"""Indexing workflow."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ingestion import loaders
from src.ingestion.chunking import chunk_document
from src.ingestion.embeddings import OpenAIEmbeddingService
from src.storage.chroma import ChromaVectorStore
from src.storage.embedded_chunk import EmbeddedChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexSource:
    """A concrete file to index.

    Attributes:
        source_file_path: Source file path to parse.
        file_name: User-facing file name to store in chunk metadata.
    """

    source_file_path: Path
    file_name: str


@dataclass(frozen=True)
class IndexingResult:
    """Summary of one indexing run.

    Attributes:
        documents_indexed: Number of source documents loaded.
        chunks_indexed: Number of embedded chunks stored.
        documents_skipped: Number of unchanged source documents skipped because
            the same source path and file hash are already indexed.
        documents_failed: Number of source documents skipped because they could
            not be loaded or parsed.
        skipped_paths: Source paths skipped because they were unchanged.
        failed_paths: Source paths that could not be loaded or parsed.
    """

    documents_indexed: int
    chunks_indexed: int
    documents_skipped: int = 0
    documents_failed: int = 0
    skipped_paths: list[str] = field(default_factory=list)
    failed_paths: list[str] = field(default_factory=list)


def index_path(
    path: Path | str,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    chunk_size: int = 512,
) -> IndexingResult:
    """Index a file or directory into the configured vector store.

    Args:
        path: File or folder to index.
        embedding_service: Service used to create chunk embeddings.
        vector_store: Store used for vector upserts.
        chunk_size: Maximum words per chunk.

    Returns:
        Counts of indexed documents and chunks.
    """
    return index_sources(
        sources_from_path(path),
        embedding_service=embedding_service,
        vector_store=vector_store,
        chunk_size=chunk_size,
    )


def index_sources(
    sources: list[IndexSource],
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    chunk_size: int = 512,
) -> IndexingResult:
    """Index concrete source files into the configured vector store.

    Args:
        sources: Source files with mandatory user-facing file names.
        embedding_service: Service used to create chunk embeddings.
        vector_store: Store used for vector upserts.
        chunk_size: Maximum words per chunk.

    Returns:
        Counts of indexed documents and chunks.
    """
    embedding_service = embedding_service or OpenAIEmbeddingService()
    vector_store = vector_store or ChromaVectorStore()

    logger.info(f"Indexing {len(sources)} source files.")
    documents_to_index = []
    documents_skipped = 0
    documents_failed = 0
    skipped_paths = []
    failed_paths = []
    for source in sources:
        try:
            file_path = source.source_file_path
            source_file_path = str(file_path.resolve())
            file_hash = loaders.file_sha256(file_path)
        except OSError:
            documents_failed += 1
            failed_paths.append(str(file_path))
            logger.warning(
                f"Skipping unreadable file {file_path}",
                exc_info=True,
            )
            continue

        if vector_store.has_source_file_path_hash(source_file_path, file_hash):
            documents_skipped += 1
            skipped_paths.append(source_file_path)
            continue

        try:
            documents_to_index.append(
                loaders.load_document(
                    file_path,
                    file_name=source.file_name,
                )
            )
        except loaders.LOAD_DOCUMENT_EXCEPTIONS:
            documents_failed += 1
            failed_paths.append(source_file_path)
            logger.warning(
                f"Skipping unsupported or failed file {file_path}",
                exc_info=True,
            )

    logger.info(f"Loaded {len(documents_to_index)} changed documents.")
    if documents_skipped:
        logger.info(f"Skipping {documents_skipped} unchanged documents.")
    if documents_failed:
        logger.info(f"Failed to load {documents_failed} documents.")

    chunks = [
        chunk
        for document in documents_to_index
        for chunk in chunk_document(document, chunk_size)
        if chunk.text.strip()
    ]
    logger.info(
        f"Created {len(chunks)} chunks from {len(documents_to_index)} documents."
    )
    logger.info(f"Embedding {len(chunks)} chunks.")
    embeddings = embedding_service.embed_texts([chunk.text for chunk in chunks])
    embedded_chunks = [
        EmbeddedChunk(
            id=chunk.id,
            text=chunk.text,
            embedding=embedding,
            metadata=chunk.metadata,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    logger.info(f"Upserting {len(embedded_chunks)} embedded chunks.")
    chunks_indexed = vector_store.upsert_chunks(embedded_chunks)
    logger.info(f"Indexed {chunks_indexed} chunks.")
    return IndexingResult(
        documents_indexed=len(documents_to_index),
        chunks_indexed=chunks_indexed,
        documents_skipped=documents_skipped,
        documents_failed=documents_failed,
        skipped_paths=skipped_paths,
        failed_paths=failed_paths,
    )


def sources_from_path(path: Path | str) -> list[IndexSource]:
    """Return concrete index sources for a path.

    Args:
        path: File or folder to index.

    Returns:
        Index sources with mandatory file names.
    """
    return [
        IndexSource(source_file_path=file_path, file_name=file_path.name)
        for file_path in loaders.source_files(path)
    ]
