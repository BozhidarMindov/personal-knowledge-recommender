"""Local file actions used by the Streamlit UI."""

import platform
import subprocess
from pathlib import Path

import streamlit as st


def open_file_from_button(source_file_path: str) -> None:
    """Open a source file from a Streamlit button callback.

    Args:
        source_file_path: Source file path stored in recommendation metadata.
    """
    path = Path(source_file_path).resolve()

    if not path.exists():
        st.session_state["open_file_error"] = f"File does not exist: {path}"
        return

    if open_file_location(path):
        st.session_state["open_file_error"] = None
        return

    st.session_state["open_file_error"] = f"Could not open file: {path}"


def open_file_location(path: Path) -> bool:
    """Open a file or reveal it in the native file manager.

    Args:
        path: Existing local file path.

    Returns:
        Whether the open command was started successfully.
    """
    try:
        system_name = platform.system()

        if system_name == "Windows":
            subprocess.Popen(["explorer", "/select,", str(path)])  # noqa: S603
        elif system_name == "Darwin":
            subprocess.Popen(["open", "-R", str(path)])  # noqa: S603
        else:
            subprocess.Popen(["xdg-open", str(path.parent)])  # noqa: S603

        return True
    except OSError:
        return False
