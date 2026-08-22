import logging

from src.ingestion.chunking import (
    chunk_document,
    get_code_chunker,
    get_text_chunker,
    source_kind_for_file_type,
    split_with_code_splitter,
    split_with_text_chunker,
)
from src.ingestion.loaders import LoadedDocument
from src.ingestion.supported_language_extensions import LANGUAGE_BY_EXTENSION


def test_chunk_document_uses_chonkie_text_chunker_for_notes(mocker) -> None:
    text_chunker = mocker.patch(
        "src.ingestion.chunking.split_with_text_chunker",
        return_value=["one two three"],
    )
    document = LoadedDocument(
        source_file_path="notes/example.md",
        text="one two three four five six",
        file_type=".md",
        file_hash="abc123",
        file_name="example.md",
    )

    chunks = chunk_document(document, chunk_size=3)

    text_chunker.assert_called_once_with(document.text, 3)
    assert chunks[0].text == "one two three"


def test_chunk_document_uses_text_chunker_for_notebooks(mocker) -> None:
    text_chunker = mocker.patch(
        "src.ingestion.chunking.split_with_text_chunker",
        return_value=["# Title\n\nprint('hello')"],
    )
    code_splitter = mocker.patch("src.ingestion.chunking.split_with_code_splitter")
    document = LoadedDocument(
        source_file_path="notebooks/analysis.ipynb",
        text="# Title\n\nprint('hello')",
        file_type=".ipynb",
        file_hash="notebook123",
        file_name="analysis.ipynb",
    )

    chunks = chunk_document(document, chunk_size=512)

    text_chunker.assert_called_once_with(document.text, 512)
    code_splitter.assert_not_called()
    assert chunks[0].text == "# Title\n\nprint('hello')"


def test_split_with_text_chunker_uses_chonkie_recursive_chunker(mocker) -> None:
    get_text_chunker.cache_clear()
    splitter = mocker.Mock()
    splitter.split_text.return_value = ["one two three"]
    chunker = mocker.patch(
        "src.ingestion.chunking.Chunker",
        return_value=splitter,
    )

    chunks = split_with_text_chunker("one two three", chunk_size=512)

    chunker.assert_called_once_with(chunker="recursive", chunk_size=512)
    splitter.split_text.assert_called_once_with("one two three")
    assert chunks == ["one two three"]


def test_split_with_text_chunker_reuses_chunker_for_same_size(mocker) -> None:
    get_text_chunker.cache_clear()
    splitter = mocker.Mock()
    splitter.split_text.side_effect = [["one two"], ["three four"]]
    chunker = mocker.patch(
        "src.ingestion.chunking.Chunker",
        return_value=splitter,
    )

    assert split_with_text_chunker("one two", chunk_size=512) == ["one two"]
    assert split_with_text_chunker("three four", chunk_size=512) == ["three four"]

    chunker.assert_called_once_with(chunker="recursive", chunk_size=512)


def test_supported_language_extensions_include_common_code_files() -> None:
    assert LANGUAGE_BY_EXTENSION[".py"] == "python"
    assert LANGUAGE_BY_EXTENSION[".js"] == "javascript"
    assert LANGUAGE_BY_EXTENSION[".ts"] == "typescript"


def test_source_kind_for_file_type_separates_code_from_documents() -> None:
    assert source_kind_for_file_type(".py") == "code"
    assert source_kind_for_file_type(".md") == "document"
    assert source_kind_for_file_type(".unknown") == "document"


def test_split_with_code_splitter_uses_extension_language(mocker) -> None:
    get_code_chunker.cache_clear()
    splitter = mocker.Mock()
    splitter.split_text.return_value = ["def hello():\n    return 1"]
    chunker = mocker.patch(
        "src.ingestion.chunking.Chunker",
        return_value=splitter,
    )

    chunks = split_with_code_splitter("def hello():\n    return 1\n", ".py")

    chunker.assert_called_once_with(
        chunker="code",
        language="python",
        chunk_size=1500,
    )
    splitter.split_text.assert_called_once_with("def hello():\n    return 1\n")
    assert chunks == ["def hello():\n    return 1"]


def test_split_with_code_splitter_reuses_chunker_for_same_language(mocker) -> None:
    get_code_chunker.cache_clear()
    splitter = mocker.Mock()
    splitter.split_text.side_effect = [["print('one')"], ["print('two')"]]
    chunker = mocker.patch(
        "src.ingestion.chunking.Chunker",
        return_value=splitter,
    )

    assert split_with_code_splitter("print('one')", ".py") == ["print('one')"]
    assert split_with_code_splitter("print('two')", ".py") == ["print('two')"]

    chunker.assert_called_once_with(
        chunker="code",
        language="python",
        chunk_size=1500,
    )


def test_chunk_document_uses_text_chunker_for_unknown_extensions(
    mocker,
) -> None:
    text_chunker = mocker.patch(
        "src.ingestion.chunking.split_with_text_chunker",
        return_value=["unknown syntax"],
    )
    code_splitter = mocker.patch("src.ingestion.chunking.split_with_code_splitter")
    document = LoadedDocument(
        source_file_path="queries/example.unknown",
        text="unknown syntax",
        file_type=".unknown",
        file_hash="unknown123",
        file_name="example.unknown",
    )

    chunks = chunk_document(document, chunk_size=512)

    text_chunker.assert_called_once_with(document.text, 512)
    code_splitter.assert_not_called()
    assert chunks[0].text == "unknown syntax"


def test_chunk_document_passes_file_type_to_code_splitter(mocker) -> None:
    code_splitter = mocker.patch(
        "src.ingestion.chunking.split_with_code_splitter",
        return_value=["print('hello')"],
    )
    document = LoadedDocument(
        source_file_path="scripts/example.py",
        text="print('hello')\n",
        file_type=".py",
        file_hash="code123",
        file_name="example.py",
    )

    chunks = chunk_document(document)

    code_splitter.assert_called_once_with(document.text, ".py")
    assert chunks[0].text == "print('hello')"


def test_chunk_document_preserves_source_metadata() -> None:
    document = LoadedDocument(
        source_file_path="notes/example.md",
        text="one two three four five six",
        file_type=".md",
        file_hash="abc123",
        file_name="Example Notes.md",
    )

    chunks = chunk_document(document, chunk_size=3)

    assert chunks
    assert chunks[0].text
    assert chunks[0].metadata["source_file_path"] == "notes/example.md"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["file_hash"] == "abc123"
    assert chunks[0].metadata["source_kind"] == "document"
    assert chunks[0].metadata["file_name"] == "Example Notes.md"


def test_chunk_document_marks_code_source_kind(mocker) -> None:
    mocker.patch(
        "src.ingestion.chunking.split_with_code_splitter",
        return_value=["print('hello')"],
    )
    document = LoadedDocument(
        source_file_path="scripts/example.py",
        text="print('hello')",
        file_type=".py",
        file_hash="code123",
        file_name="example.py",
    )

    chunks = chunk_document(document)

    assert chunks
    assert chunks[0].metadata["source_kind"] == "code"


def test_chunk_document_falls_back_to_text_chunker_when_code_splitter_fails(
    mocker,
    caplog,
) -> None:
    caplog.set_level(logging.WARNING)
    mocker.patch(
        "src.ingestion.chunking.split_with_code_splitter",
        side_effect=TypeError("parser expected str"),
    )
    text_chunker = mocker.patch(
        "src.ingestion.chunking.split_with_text_chunker",
        return_value=["alpha beta gamma"],
    )
    document = LoadedDocument(
        source_file_path="scripts/example.py",
        text="alpha beta gamma delta epsilon",
        file_type=".py",
        file_hash="code123",
        file_name="example.py",
    )

    chunks = chunk_document(document, chunk_size=3)

    text_chunker.assert_called_once_with(document.text, 3)
    assert chunks[0].text == "alpha beta gamma"
    assert all(
        chunk.metadata["source_file_path"] == "scripts/example.py" for chunk in chunks
    )
    assert all(chunk.metadata["file_type"] == ".py" for chunk in chunks)
    assert "Falling back to Chonkie recursive chunker" in caplog.text
    assert "scripts/example.py" in caplog.text
