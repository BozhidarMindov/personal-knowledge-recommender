from hashlib import sha256
from pathlib import Path

from src.ui.upload_tab import (
    save_uploaded_files,
    upload_directory,
)


class FakeUploadedFile:
    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self._content = content

    def getbuffer(self) -> memoryview:
        return memoryview(self._content)


def test_save_uploaded_files_uses_safe_names_under_upload_directory(tmp_path) -> None:
    code_content = b"print('hello')"
    files = [
        FakeUploadedFile("../notes.md", b"# Notes"),
        FakeUploadedFile("nested\\snippet.py", code_content),
    ]

    saved_paths = save_uploaded_files(files, tmp_path)

    assert [saved.source_file_path for saved in saved_paths] == [
        tmp_path / f"{sha256(b'# Notes').hexdigest()}.md",
        tmp_path / f"{sha256(code_content).hexdigest()}.py",
    ]
    assert [saved.file_name for saved in saved_paths] == ["notes.md", "snippet.py"]
    assert saved_paths[0].source_file_path.read_bytes() == b"# Notes"
    assert saved_paths[1].source_file_path.read_bytes() == b"print('hello')"


def test_save_uploaded_files_uses_content_hash_for_duplicate_filenames(
    tmp_path,
) -> None:
    files = [
        FakeUploadedFile("lecture.pdf", b"first pdf"),
        FakeUploadedFile("lecture.pdf", b"second pdf"),
    ]

    saved_paths = save_uploaded_files(files, tmp_path)

    assert [saved.source_file_path for saved in saved_paths] == [
        tmp_path / f"{sha256(b'first pdf').hexdigest()}.pdf",
        tmp_path / f"{sha256(b'second pdf').hexdigest()}.pdf",
    ]
    assert [saved.file_name for saved in saved_paths] == [
        "lecture.pdf",
        "lecture.pdf",
    ]
    assert saved_paths[0].source_file_path.read_bytes() == b"first pdf"
    assert saved_paths[1].source_file_path.read_bytes() == b"second pdf"


def test_save_uploaded_files_deduplicates_identical_content(tmp_path) -> None:
    files = [
        FakeUploadedFile("first-name.pdf", b"same pdf"),
        FakeUploadedFile("second-name.pdf", b"same pdf"),
    ]

    saved_paths = save_uploaded_files(files, tmp_path)

    expected_path = tmp_path / f"{sha256(b'same pdf').hexdigest()}.pdf"
    assert [saved.source_file_path for saved in saved_paths] == [
        expected_path,
        expected_path,
    ]
    assert [saved.file_name for saved in saved_paths] == [
        "first-name.pdf",
        "second-name.pdf",
    ]
    assert expected_path.read_bytes() == b"same pdf"


def test_upload_directory_defaults_to_data_for_stale_settings_object() -> None:
    class StaleSettings:
        pass

    assert upload_directory(StaleSettings()) == Path("data/uploads")


def test_render_upload_files_tab_reuses_shared_indexing_helper() -> None:
    from src.ui.upload_tab import render_upload_files_tab

    source = __import__("inspect").getsource(render_upload_files_tab)

    assert "index_paths(" in source
    assert "for saved_path in saved_paths" not in source


def test_upload_tab_uses_default_chunk_size_without_user_control() -> None:
    from src.ui.upload_tab import render_upload_files_tab

    source = __import__("inspect").getsource(render_upload_files_tab)

    assert "Chunk size" not in source
    assert "number_input" not in source
    assert "chunk_size=" not in source


def test_upload_tab_clears_file_uploader_after_submit() -> None:
    from src.ui.upload_tab import render_upload_files_tab

    source = __import__("inspect").getsource(render_upload_files_tab)

    assert 'st.form("index-form", clear_on_submit=True)' in source
    assert "index_uploader_key" not in source
    assert "reset_index_uploader" not in source
    assert "st.rerun()" not in source


def test_upload_tab_renders_dialog_summary_after_indexing() -> None:
    from src.ui.dialogs import render_index_dialog, render_index_summary_dialog
    from src.ui.upload_tab import render_upload_files_tab

    source = __import__("inspect").getsource(render_upload_files_tab)
    summary_source = __import__("inspect").getsource(render_index_summary_dialog)
    dialog_source = __import__("inspect").getsource(render_index_dialog)

    assert "render_index_summary_dialog(summary)" in source
    assert "render_index_dialog(" in summary_source
    assert 'title="Indexing complete"' in summary_source
    assert 'icon=":material/check_circle:"' in summary_source
    assert "st.dialog(title, icon=icon)" in dialog_source
    assert 'indexed.metric("Indexed", documents_indexed)' in dialog_source
    assert 'chunks.metric("Chunks", chunks_indexed)' in dialog_source
    assert "st.toast(" not in source
    assert "st.status(" not in source
    assert 'clear_submitted = st.form_submit_button("Clear")' not in source
    assert "latest_index_status" not in source


def test_upload_tab_logs_errors_and_shows_exception_details() -> None:
    from src.ui.dialogs import render_index_summary_dialog
    from src.ui.upload_tab import render_upload_files_tab

    source = __import__("inspect").getsource(render_upload_files_tab)
    summary_source = __import__("inspect").getsource(render_index_summary_dialog)

    assert 'logger.exception("Indexing failed.")' in source
    assert "render_index_dialog(" in summary_source
    assert "render_exception_details(exc)" in source
