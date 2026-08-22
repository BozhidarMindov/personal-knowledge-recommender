"""Folder indexing tab."""

import logging
from pathlib import Path

import streamlit as st

from src.config import Settings
from src.ingestion.indexing import sources_from_path
from src.ui.dialogs import (
    index_paths,
    render_exception_details,
    render_index_summary_dialog,
)

logger = logging.getLogger(__name__)


def render_index_folder_tab(settings: Settings) -> None:
    """Render folder indexing controls.

    Args:
        settings: Application settings for storage and embedding defaults.
    """
    with st.form("index-folder-form"):
        folder_path_input = st.text_input("Absolute folder path")
        submitted = st.form_submit_button("Index folder")

    if not submitted:
        return

    if not folder_path_input.strip():
        st.warning("Enter an absolute folder path to index.")
        return

    folder_path = Path(folder_path_input.strip())
    if not folder_path.is_absolute():
        st.warning("Enter an absolute folder path.")
        return
    if not folder_path.exists() or not folder_path.is_dir():
        st.warning("Folder does not exist.")
        return

    with st.spinner("Indexing"):
        try:
            summary = index_paths(sources_from_path(folder_path), settings)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Indexing failed.")
            st.error(f"Indexing failed: {exc}")
            render_exception_details(exc)
            return

    render_index_summary_dialog(summary)
