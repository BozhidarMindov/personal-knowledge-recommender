import json
from os.path import relpath
from pathlib import Path
from types import SimpleNamespace

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import TableFormerMode

from src.ingestion.loaders import (
    get_docling_reader,
    load_document,
    normalize_docling_annotations,
    source_files,
)


class FakeDoclingDocument:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeDoclingReader:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def lazy_load_data(self, file_path: Path) -> list[FakeDoclingDocument]:
        return [FakeDoclingDocument(f"parsed {file_path.suffix}")]


class FakeMarkdownDocument:
    def __init__(self, markdown: str) -> None:
        self.markdown = markdown
        self.export_kwargs = {}

    def export_to_markdown(self, **kwargs) -> str:
        self.export_kwargs = kwargs
        return self.markdown


class FakeConversionResult:
    def __init__(self, document: FakeMarkdownDocument) -> None:
        self.document = document


class FakePdfConverter:
    def __init__(self, document: FakeMarkdownDocument) -> None:
        self.document = document

    def convert(self, file_path: Path) -> FakeConversionResult:
        return FakeConversionResult(self.document)


def test_load_document_parses_rich_documents_with_docling(
    tmp_path: Path,
    mocker,
) -> None:
    get_docling_reader.cache_clear()
    docling_reader = mocker.patch(
        "src.ingestion.loaders.DoclingReader",
        return_value=FakeDoclingReader(),
    )
    doc_path = tmp_path / "slides.pptx"
    doc_path.write_bytes(b"fake pptx content")

    document = load_document(doc_path, doc_path.name)

    assert document.text == "parsed .pptx"
    assert document.file_type == ".pptx"
    assert document.file_hash
    assert docling_reader.call_args.kwargs["export_type"] == "markdown"


def test_load_document_routes_pdfs_through_document_parser(
    tmp_path: Path,
    mocker,
) -> None:
    parse_document = mocker.patch(
        "src.ingestion.loaders.parse_document",
        return_value="parsed through common parser",
    )
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF fake content")

    document = load_document(pdf_path, pdf_path.name)

    assert document.text == "parsed through common parser"
    parse_document.assert_called_once_with(pdf_path.resolve())


def test_load_document_describes_pdf_pictures_with_openai(
    tmp_path: Path,
    mocker,
) -> None:
    markdown_document = FakeMarkdownDocument(
        '<!--<annotation kind="description">-->parsed code image<!--</annotation/>-->'
    )
    document_converter = mocker.patch(
        "src.ingestion.loaders.DocumentConverter",
        return_value=FakePdfConverter(markdown_document),
    )
    mocker.patch(
        "src.ingestion.loaders.load_settings",
        return_value=SimpleNamespace(
            openai_api_key="test-api-key",
            vision_model="gpt-5.4-nano",
            openai_base_url="https://api.openai.com/v1",
            use_pdf_vision=True,
        ),
    )
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF fake content")

    document = load_document(pdf_path, pdf_path.name)

    assert document.text == "<image_description>parsed code image</image_description>"
    format_option = document_converter.call_args.kwargs["format_options"][
        InputFormat.PDF
    ]
    pipeline_options = format_option.pipeline_options
    assert format_option.backend is PyPdfiumDocumentBackend
    assert pipeline_options.do_ocr is False
    assert pipeline_options.enable_remote_services is True
    assert pipeline_options.generate_picture_images is True
    assert pipeline_options.do_picture_description is True
    assert pipeline_options.table_structure_options.mode is TableFormerMode.ACCURATE
    assert str(pipeline_options.picture_description_options.url) == (
        "https://api.openai.com/v1/chat/completions"
    )
    assert pipeline_options.picture_description_options.headers == {
        "Authorization": "Bearer test-api-key",
    }
    assert pipeline_options.picture_description_options.params == {
        "model": "gpt-5.4-nano",
        "max_completion_tokens": 256,
    }
    assert "visible text, code" in pipeline_options.picture_description_options.prompt
    assert markdown_document.export_kwargs["image_placeholder"] == ""
    assert markdown_document.export_kwargs["include_annotations"] is True
    assert markdown_document.export_kwargs["mark_annotations"] is True


def test_load_document_skips_pdf_vision_when_disabled(
    tmp_path: Path,
    mocker,
) -> None:
    markdown_document = FakeMarkdownDocument("plain pdf text")
    document_converter = mocker.patch(
        "src.ingestion.loaders.DocumentConverter",
        return_value=FakePdfConverter(markdown_document),
    )
    create_picture_description_options = mocker.patch(
        "src.ingestion.loaders.create_picture_description_options"
    )
    mocker.patch(
        "src.ingestion.loaders.load_settings",
        return_value=SimpleNamespace(
            openai_api_key=None,
            vision_model="gpt-5.4-nano",
            openai_base_url="https://api.openai.com/v1",
            use_pdf_vision=False,
        ),
    )
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF fake content")

    document = load_document(pdf_path, pdf_path.name)

    assert document.text == "plain pdf text"
    format_option = document_converter.call_args.kwargs["format_options"][
        InputFormat.PDF
    ]
    pipeline_options = format_option.pipeline_options
    assert pipeline_options.enable_remote_services is False
    assert pipeline_options.generate_picture_images is False
    assert pipeline_options.do_picture_description is False
    create_picture_description_options.assert_not_called()


def test_normalize_docling_annotations_marks_image_descriptions() -> None:
    content = (
        "Before\n"
        '<!--<annotation kind="description">-->\n'
        "def hello():\n"
        "    return 1\n"
        "<!--</annotation/>-->\n"
        "After"
    )

    assert normalize_docling_annotations(content) == (
        "Before\n"
        "<image_description>\n"
        "def hello():\n"
        "    return 1\n"
        "</image_description>\n"
        "After"
    )


def test_load_document_reuses_docling_reader(
    tmp_path: Path,
    mocker,
) -> None:
    get_docling_reader.cache_clear()
    docling_reader = mocker.patch(
        "src.ingestion.loaders.DoclingReader",
        return_value=FakeDoclingReader(),
    )
    first_path = tmp_path / "first.pptx"
    second_path = tmp_path / "second.pptx"
    first_path.write_bytes(b"first slides")
    second_path.write_bytes(b"second slides")

    documents = [load_document(path, path.name) for path in source_files(tmp_path)]

    assert len(documents) == 2
    docling_reader.assert_called_once()


def test_source_files_returns_sorted_files(tmp_path: Path) -> None:
    first_path = tmp_path / "a.md"
    second_path = tmp_path / "nested" / "b.md"
    second_path.parent.mkdir()
    second_path.write_text("second", encoding="utf-8")
    first_path.write_text("first", encoding="utf-8")

    assert source_files(tmp_path) == [first_path, second_path]


def test_load_document_reads_markdown_as_plain_text(tmp_path: Path) -> None:
    note_path = tmp_path / "note.md"
    note_path.write_text("# Note\nUseful content", encoding="utf-8")

    document = load_document(note_path, note_path.name)

    assert document.text == "# Note\nUseful content"
    assert document.file_type == ".md"


def test_load_document_reads_code_as_plain_text(tmp_path: Path) -> None:
    code_path = tmp_path / "snippet.py"
    code_path.write_text("def example():\n    return 1\n", encoding="utf-8")

    relative_path = Path(relpath(code_path, Path.cwd()))
    document = load_document(relative_path, code_path.name)

    assert document.source_file_path == str(code_path.resolve())
    assert document.text == "def example():\n    return 1\n"
    assert document.file_type == ".py"


def test_load_document_reads_unknown_text_suffix_as_plain_text(tmp_path: Path) -> None:
    code_path = tmp_path / "query.sql"
    code_path.write_text("SELECT 1;\n", encoding="utf-8")

    document = load_document(code_path, code_path.name)

    assert document.text == "SELECT 1;\n"
    assert document.file_type == ".sql"


def test_load_document_extracts_notebook_cell_sources_without_outputs(
    tmp_path: Path,
) -> None:
    notebook_path = tmp_path / "analysis.ipynb"
    notebook_path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "source": ["# Title\n", "Notebook notes"],
                    },
                    {
                        "cell_type": "code",
                        "source": ["print('hello')\n"],
                        "outputs": [
                            {
                                "output_type": "stream",
                                "text": ["large generated output"],
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    document = load_document(notebook_path, notebook_path.name)

    assert document.text == (
        "## Markdown cell 0\n\n"
        "# Title\nNotebook notes\n\n"
        "## Code cell 1\n\n"
        "```python\nprint('hello')\n```"
    )
    assert "large generated output" not in document.text
    assert document.file_type == ".ipynb"


def test_load_document_rejects_binary_files(tmp_path: Path) -> None:
    ignored_path = tmp_path / "image.png"
    ignored_path.write_bytes(b"\x80\x81\x82")

    try:
        load_document(ignored_path, ignored_path.name)
    except UnicodeDecodeError:
        return

    raise AssertionError("Expected binary file to fail UTF-8 decoding.")
