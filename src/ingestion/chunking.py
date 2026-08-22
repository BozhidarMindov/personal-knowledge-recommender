"""Text and code chunking helpers."""

import logging
from dataclasses import dataclass
from functools import lru_cache

from llama_index.node_parser.chonkie import Chunker

from src.ingestion.loaders import LoadedDocument
from src.ingestion.supported_language_extensions import LANGUAGE_BY_EXTENSION

logger = logging.getLogger(__name__)


RECURSIVE_CHUNK_SUFFIXES = {
    ".docx",
    ".htm",
    ".html",
    ".ipynb",
    ".md",
    ".mdx",
    ".pdf",
    ".pptx",
    ".txt",
}
SOURCE_KIND_CODE = "code"
SOURCE_KIND_DOCUMENT = "document"


@dataclass(frozen=True)
class TextChunk:
    """A chunk of source text with retrieval metadata.

    Attributes:
        id: Stable chunk identifier.
        text: Chunk text content.
        metadata: Retrieval and provenance metadata for the chunk.
    """

    id: str
    text: str
    metadata: dict[str, str | int | float | bool]


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = 512,
) -> list[TextChunk]:
    """Split one loaded document into metadata-rich chunks.

    Args:
        document: Loaded source document to split.
        chunk_size: Chonkie text chunk size for non-code files and code fallback.

    Returns:
        Text chunks with source metadata attached.
    """
    if (
        document.file_type in LANGUAGE_BY_EXTENSION
        and document.file_type not in RECURSIVE_CHUNK_SUFFIXES
    ):
        try:
            text_chunks = split_with_code_splitter(document.text, document.file_type)
        except (TypeError, ValueError):
            logger.warning(
                f"Falling back to Chonkie recursive chunker for "
                f"{document.source_file_path} "
                f"after code splitting failed.",
                exc_info=True,
            )
            text_chunks = split_with_text_chunker(
                document.text,
                chunk_size,
            )
    else:
        text_chunks = split_with_text_chunker(
            document.text,
            chunk_size,
        )

    return [
        TextChunk(
            id=f"{document.file_hash}:{index}",
            text=text,
            metadata={
                "source_file_path": document.source_file_path,
                "file_type": document.file_type,
                "source_kind": source_kind_for_file_type(document.file_type),
                "file_hash": document.file_hash,
                "chunk_index": index,
                "file_name": document.file_name,
            },
        )
        for index, text in enumerate(text_chunks)
    ]


def source_kind_for_file_type(file_type: str) -> str:
    """Classify a file extension as broad source metadata.

    Args:
        file_type: Lowercase source file extension.

    Returns:
        `code` when the extension is handled as source code, otherwise
        `document`.
    """
    if file_type in LANGUAGE_BY_EXTENSION and file_type not in RECURSIVE_CHUNK_SUFFIXES:
        return SOURCE_KIND_CODE
    return SOURCE_KIND_DOCUMENT


def split_with_code_splitter(text: str, file_type: str) -> list[str]:
    """Split source code with Chonkie's code chunker.

    Args:
        text: Source code to split.
        file_type: Lowercase source file extension.

    Returns:
        Code chunks from Chonkie's code chunker.
    """
    if file_type not in LANGUAGE_BY_EXTENSION:
        raise ValueError(f"Unsupported code file extension: {file_type}")
    language = LANGUAGE_BY_EXTENSION[file_type]
    return get_code_chunker(language, 1500).split_text(text)


def split_with_text_chunker(
    text: str,
    chunk_size: int,
) -> list[str]:
    """Split text with Chonkie's recursive chunker.

    Args:
        text: Text to split.
        chunk_size: Maximum chunk size.

    Returns:
        Text chunks from Chonkie's recursive chunker.
    """
    return get_text_chunker(chunk_size).split_text(text)


@lru_cache
def get_code_chunker(language: str, chunk_size: int) -> Chunker:
    """Return a cached Chonkie code chunker.

    Args:
        language: Chonkie language key for the source text.
        chunk_size: Maximum chunk size.

    Returns:
        A cached Chonkie code chunker for the language and chunk size.
    """
    return Chunker(
        chunker="code",
        language=language,
        chunk_size=chunk_size,
    )


@lru_cache
def get_text_chunker(chunk_size: int) -> Chunker:
    """Return a cached Chonkie recursive text chunker.

    Args:
        chunk_size: Maximum chunk size.

    Returns:
        A cached Chonkie recursive chunker for the chunk size.
    """
    return Chunker(chunker="recursive", chunk_size=chunk_size)
