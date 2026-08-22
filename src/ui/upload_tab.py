"""Upload-file indexing tab."""

import logging
from hashlib import sha256
from pathlib import Path
from typing import Protocol

import streamlit as st

from src.config import Settings
from src.ingestion.indexing import IndexSource
from src.ui.dialogs import (
    index_paths,
    render_exception_details,
    render_index_summary_dialog,
)

logger = logging.getLogger(__name__)


class UploadedFile(Protocol):
    """File-like object returned by Streamlit's file uploader.

    Attributes:
        name: Original uploaded filename.
    """

    name: str

    def getbuffer(self) -> memoryview:
        """Return uploaded file bytes.

        Returns:
            Uploaded file content as a memory view.
        """
        ...


def render_upload_files_tab(settings: Settings) -> None:
    """Render upload indexing controls.

    Args:
        settings: Application settings for storage and embedding defaults.
    """
    with st.form("index-form", clear_on_submit=True):
        uploaded_files = st.file_uploader(
            "Drop files here or choose files",
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button("Index")

    if not submitted:
        return

    if not uploaded_files:
        st.warning("Choose at least one file to index.")
        return

    upload_dir = upload_directory(settings)
    saved_paths = save_uploaded_files(uploaded_files, upload_dir)

    with st.spinner("Indexing"):
        try:
            summary = index_paths(saved_paths, settings)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Indexing failed.")
            st.error(f"Indexing failed: {exc}")
            render_exception_details(exc)
            return

    render_index_summary_dialog(summary)


def save_uploaded_files(
    uploaded_files: list[UploadedFile],
    upload_dir: Path,
) -> list[IndexSource]:
    """Persist uploaded files under a local upload directory.

    Args:
        uploaded_files: Streamlit uploaded files to save.
        upload_dir: Directory where files should be stored.

    Returns:
        Saved upload records in upload order.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for uploaded_file in uploaded_files:
        content = uploaded_file.getbuffer()
        saved_path = upload_path_for_content(
            upload_dir=upload_dir,
            filename=uploaded_file.name,
            content=content,
        )
        if not saved_path.exists():
            saved_path.write_bytes(content)
        saved_paths.append(
            IndexSource(
                source_file_path=saved_path,
                file_name=safe_uploaded_filename(uploaded_file.name),
            )
        )
    return saved_paths


def upload_path_for_content(
    upload_dir: Path,
    filename: str,
    content: memoryview,
) -> Path:
    """Build the content-addressed path for an uploaded file.

    Args:
        upload_dir: Directory where uploaded files are stored.
        filename: Uploaded filename used only for the file suffix.
        content: Uploaded file bytes.

    Returns:
        Path under `upload_dir` named with the content SHA-256 and suffix.
    """
    safe_name = Path(filename.replace("\\", "/")).name
    suffix = Path(safe_name).suffix
    file_hash = sha256(content).hexdigest()
    return upload_dir / f"{file_hash}{suffix}"


def safe_uploaded_filename(filename: str) -> str:
    """Return the basename for an uploaded filename.

    Args:
        filename: Uploaded filename that may include path separators.

    Returns:
        Filename basename safe for display.
    """
    return Path(filename.replace("\\", "/")).name


def upload_directory(settings: Settings) -> Path:
    """Resolve the upload directory for persisted Streamlit uploads.

    Args:
        settings: Application settings. During Streamlit hot reloads this can be
            an older settings object that predates `data_dir`.

    Returns:
        Directory used for uploaded files.
    """
    data_dir = getattr(settings, "data_dir", Path("data"))
    return data_dir / "uploads"
