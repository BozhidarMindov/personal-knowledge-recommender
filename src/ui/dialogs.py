"""Shared Streamlit dialogs and indexing helpers."""

import logging
import traceback
from dataclasses import dataclass

import streamlit as st

from src.config import Settings
from src.ingestion.embeddings import OpenAIEmbeddingService
from src.ingestion.indexing import IndexSource, index_sources
from src.storage.chroma import ChromaVectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexSummary:
    """Aggregated indexing result counts."""

    documents_indexed: int
    chunks_indexed: int
    documents_skipped: int
    documents_failed: int
    skipped_paths: list[str]
    failed_paths: list[str]


def index_paths(sources: list[IndexSource], settings: Settings) -> IndexSummary:
    """Index one or more source files and aggregate result counts.

    Args:
        sources: Source files to index.
        settings: Application settings for storage and embedding defaults.

    Returns:
        Aggregated indexing result counts.
    """
    vector_store = ChromaVectorStore(
        persist_directory=settings.chroma_db_dir,
        collection_name=settings.chroma_collection,
    )
    embedding_service = OpenAIEmbeddingService(model=settings.embedding_model)
    result = index_sources(
        sources,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return IndexSummary(
        documents_indexed=result.documents_indexed,
        chunks_indexed=result.chunks_indexed,
        documents_skipped=result.documents_skipped,
        documents_failed=result.documents_failed,
        skipped_paths=result.skipped_paths,
        failed_paths=result.failed_paths,
    )


def render_index_summary_dialog(summary: IndexSummary) -> None:
    """Render the appropriate indexing summary dialog.

    Args:
        summary: Aggregated indexing result counts.
    """
    if summary.documents_failed:
        render_index_dialog(
            title="Indexing finished with failed files",
            icon=":material/warning:",
            documents_indexed=summary.documents_indexed,
            documents_skipped=summary.documents_skipped,
            documents_failed=summary.documents_failed,
            chunks_indexed=summary.chunks_indexed,
            skipped_paths=summary.skipped_paths,
            failed_paths=summary.failed_paths,
        )
        return

    render_index_dialog(
        title="Indexing complete",
        icon=":material/check_circle:",
        documents_indexed=summary.documents_indexed,
        documents_skipped=summary.documents_skipped,
        documents_failed=summary.documents_failed,
        chunks_indexed=summary.chunks_indexed,
        skipped_paths=summary.skipped_paths,
        failed_paths=summary.failed_paths,
    )


def render_index_dialog(
    title: str,
    icon: str,
    documents_indexed: int,
    documents_skipped: int,
    documents_failed: int,
    chunks_indexed: int,
    skipped_paths: list[str],
    failed_paths: list[str],
) -> None:
    """Render a dismissible indexing summary dialog.

    Args:
        title: Dialog title.
        icon: Dialog icon.
        documents_indexed: Number of files indexed.
        documents_skipped: Number of unchanged files skipped.
        documents_failed: Number of files that failed to load.
        chunks_indexed: Number of chunks stored.
        skipped_paths: Unchanged source paths skipped.
        failed_paths: Source paths that failed to load.
    """

    @st.dialog(title, icon=icon)
    def dialog() -> None:
        """Render indexing result details inside the dialog."""
        if documents_failed:
            st.warning("Some files failed to load. See the terminal logs.")
        indexed, skipped, failed, chunks = st.columns(4)
        indexed.metric("Indexed", documents_indexed)
        skipped.metric("Skipped", documents_skipped)
        failed.metric("Failed", documents_failed)
        chunks.metric("Chunks", chunks_indexed)
        if skipped_paths:
            with st.expander("Skipped files"):
                st.code("\n".join(skipped_paths), language="text")
        if failed_paths:
            with st.expander("Failed files"):
                st.code("\n".join(failed_paths), language="text")

    dialog()


def render_exception_details(exc: Exception) -> None:
    """Render expandable exception details for local debugging.

    Args:
        exc: Exception raised during indexing or recommendation.
    """
    with st.expander("Error details"):
        st.code("".join(traceback.format_exception(exc)), language="text")
