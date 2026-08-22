"""File loading helpers."""

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    PictureDescriptionApiOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from llama_index.readers.docling import DoclingReader

from src.config import load_settings

logger = logging.getLogger(__name__)

DOCLING_SUFFIXES = {
    ".docx",
    ".html",
    ".pdf",
    ".pptx",
}

NOTEBOOK_SUFFIXES = {
    ".ipynb",
}

LOAD_DOCUMENT_EXCEPTIONS = (UnicodeDecodeError, ValueError, RuntimeError, OSError)
PAGE_BREAK_PLACEHOLDER = "<!-- page_break -->"
IMAGE_DESCRIPTION_START = "<image_description>"
IMAGE_DESCRIPTION_END = "</image_description>"
PDF_PICTURE_DESCRIPTION_PROMPT = (
    "Extract the visible text, code, labels, and important diagram content from "
    "this image. Preserve code formatting when possible. Return only content "
    "visible in the image; do not add explanations or guesses."
)


@dataclass(frozen=True)
class LoadedDocument:
    """Text extracted from one source file.

    Attributes:
        source_file_path: Source file path.
        text: Extracted text content.
        file_type: Lowercase source file extension.
        file_hash: SHA-256 hash of the original file bytes.
        file_name: User-facing file name.
    """

    source_file_path: str
    text: str
    file_type: str
    file_hash: str
    file_name: str


def source_files(path: Path | str) -> list[Path]:
    """Return source files to consider for indexing.

    Args:
        path: File or directory to scan.

    Returns:
        File paths sorted for reproducible directory indexing.
    """
    source_path = Path(path)
    files = [source_path] if source_path.is_file() else sorted(source_path.rglob("*"))
    return [file_path for file_path in files if file_path.is_file()]


def file_sha256(path: Path | str) -> str:
    """Calculate a file SHA-256 hash without parsing document content.

    Args:
        path: File path to hash.

    Returns:
        SHA-256 hash of the file bytes.
    """
    return sha256(Path(path).read_bytes()).hexdigest()


def load_document(path: Path | str, file_name: str) -> LoadedDocument:
    """Load text and metadata from one file.

    Args:
        path: File path to load.
        file_name: User-facing file name.

    Returns:
        Loaded document text and source metadata.
    """
    file_path = Path(path).resolve()
    file_type = file_path.suffix.lower()
    content = file_path.read_bytes()
    if file_type in DOCLING_SUFFIXES:
        text = parse_document(file_path)
    elif file_type in NOTEBOOK_SUFFIXES:
        text = parse_notebook(content)
    else:
        text = decode_text(content)
    return LoadedDocument(
        source_file_path=str(file_path),
        text=text,
        file_type=file_type,
        file_hash=sha256(content).hexdigest(),
        file_name=file_name,
    )


def decode_text(content: bytes) -> str:
    """Decode plain text files.

    Args:
        content: Raw file bytes.

    Returns:
        UTF-8 decoded text with Windows newlines normalized.

    Raises:
        UnicodeDecodeError: If the file is not valid UTF-8 text.
    """
    return content.decode("utf-8").replace("\r\n", "\n")


def parse_notebook(content: bytes) -> str:
    """Extract markdown, raw, and code cells from a Jupyter notebook.

    Args:
        content: Raw notebook bytes.

    Returns:
        The joined notebook cells as a single string.
    """
    notebook = json.loads(decode_text(content))
    parts = []

    for index, cell in enumerate(notebook.get("cells", [])):
        cell_type = cell.get("cell_type")
        source = source_text(cell.get("source", "")).strip()

        if not source or cell_type not in {"code", "markdown", "raw"}:
            continue

        if cell_type == "code":
            parts.append(f"## Code cell {index}\n\n```python\n{source}\n```")
        else:
            parts.append(f"## {cell_type.title()} cell {index}\n\n{source}")

    return "\n\n".join(parts)


def source_text(source: Any) -> str:
    """Normalize a Jupyter cell source value to text.

    Args:
        source: Jupyter cell source value.

    Returns:
        Either a string or a list of strings joined with newlines.
    """
    if isinstance(source, list):
        return "".join(str(line) for line in source)
    return str(source)


def parse_document(path: Path) -> str:
    """Parse a rich document file with Docling.

    Args:
        path: Document path to parse.

    Returns:
        Extracted document text.
    """
    if path.suffix.lower() == ".pdf":
        return parse_pdf_document(path)

    documents = get_docling_reader().lazy_load_data(path)
    return "\n".join(document.text for document in documents).strip()


def parse_pdf_document(path: Path) -> str:
    """Parse a PDF with Docling picture descriptions enabled.

    Args:
        path: PDF path to parse.

    Returns:
        Extracted markdown, including image-description text when available.
    """
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=create_pdf_pipeline_options(),
                backend=PyPdfiumDocumentBackend,
            ),
        }
    )
    doc = converter.convert(path).document
    content = doc.export_to_markdown(
        image_placeholder="",
        page_break_placeholder=PAGE_BREAK_PLACEHOLDER,
        include_annotations=True,
        mark_annotations=True,
    )
    parsed_content = normalize_docling_annotations(content).strip()
    return parsed_content


def create_pdf_pipeline_options() -> PdfPipelineOptions:
    """Create Docling PDF options for OpenAI-backed picture descriptions.

    Returns:
        PDF pipeline options, optionally configured for picture descriptions.
    """
    settings = load_settings()
    options = PdfPipelineOptions(
        enable_remote_services=settings.use_pdf_vision,
        do_ocr=False,
        do_table_structure=True,
        generate_picture_images=settings.use_pdf_vision,
        do_picture_description=settings.use_pdf_vision,
        table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE),
    )
    if settings.use_pdf_vision:
        options.picture_description_options = create_picture_description_options()
    return options


def create_picture_description_options() -> PictureDescriptionApiOptions:
    """Create OpenAI-compatible API options for Docling picture descriptions.

    Returns:
        Picture description options for Docling's remote VLM integration.

    Raises:
        ValueError: If `OPENAI_API_KEY` is not configured.
    """
    settings = load_settings()
    if not settings.openai_api_key:
        raise ValueError("Set OPENAI_API_KEY before indexing PDFs with images.")

    return PictureDescriptionApiOptions(
        url=f"{settings.openai_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        params={
            "model": settings.vision_model,
            "max_completion_tokens": 256,
        },
        prompt=PDF_PICTURE_DESCRIPTION_PROMPT,
        timeout=90,
    )


def normalize_docling_annotations(content: str) -> str:
    """Convert Docling description annotation comments to stable tags.

    Args:
        content: Markdown exported by Docling.

    Returns:
        Markdown with picture-description annotation comments replaced by
        explicit image-description tags.
    """
    return content.replace(
        '<!--<annotation kind="description">-->',
        IMAGE_DESCRIPTION_START,
    ).replace("<!--</annotation/>-->", IMAGE_DESCRIPTION_END)


@lru_cache(maxsize=1)
def get_docling_reader() -> DoclingReader:
    """Return the shared Docling reader instance.

    Returns:
        A cached Docling reader configured for markdown export.
    """
    return DoclingReader(export_type="markdown")
