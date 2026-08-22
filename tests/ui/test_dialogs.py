import inspect
from types import SimpleNamespace

from src.ingestion.indexing import IndexSource
from src.ui.dialogs import index_paths, render_index_dialog, render_index_summary_dialog


def test_index_paths_reuses_embedding_service_for_all_sources(tmp_path, mocker) -> None:
    settings = SimpleNamespace(
        chroma_db_dir=tmp_path / "chroma",
        chroma_collection="personal_knowledge",
        embedding_model="text-embedding-3-small",
    )
    embedding_service = object()
    vector_store = object()
    openai_embedding_service = mocker.patch(
        "src.ui.dialogs.OpenAIEmbeddingService",
        return_value=embedding_service,
    )
    mocker.patch(
        "src.ui.dialogs.ChromaVectorStore",
        return_value=vector_store,
    )
    index_sources = mocker.patch(
        "src.ui.dialogs.index_sources",
        return_value=SimpleNamespace(
            documents_indexed=2,
            chunks_indexed=4,
            documents_skipped=0,
            documents_failed=0,
            skipped_paths=[],
            failed_paths=[],
        ),
    )

    summary = index_paths(
        [
            IndexSource(tmp_path / "first.md", "First.md"),
            IndexSource(tmp_path / "second.md", "second.md"),
        ],
        settings,
    )

    openai_embedding_service.assert_called_once_with(model="text-embedding-3-small")
    index_sources.assert_called_once_with(
        [
            IndexSource(tmp_path / "first.md", "First.md"),
            IndexSource(tmp_path / "second.md", "second.md"),
        ],
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    assert summary.documents_indexed == 2
    assert summary.chunks_indexed == 4


def test_index_tab_reports_skipped_unchanged_documents() -> None:
    dialog_source = inspect.getsource(render_index_dialog)
    helper_source = inspect.getsource(index_paths)

    assert "documents_skipped=result.documents_skipped" in helper_source
    assert "skipped_paths=result.skipped_paths" in helper_source
    assert 'skipped.metric("Skipped", documents_skipped)' in dialog_source
    assert "skipped_paths" in dialog_source


def test_index_tab_reports_failed_documents() -> None:
    dialog_source = inspect.getsource(render_index_dialog)
    summary_source = inspect.getsource(render_index_summary_dialog)
    helper_source = inspect.getsource(index_paths)

    assert "documents_failed=result.documents_failed" in helper_source
    assert "failed_paths=result.failed_paths" in helper_source
    assert "if summary.documents_failed:" in summary_source
    assert 'title="Indexing finished with failed files"' in summary_source
    assert 'icon=":material/warning:"' in summary_source
    assert 'failed.metric("Failed", documents_failed)' in dialog_source
    assert "failed_paths" in dialog_source
    assert "Some files failed to load. See the terminal logs." in dialog_source
