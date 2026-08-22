from hashlib import sha256
from pathlib import Path

from src.ingestion.indexing import IndexSource, index_path, index_sources
from src.ingestion.loaders import LoadedDocument


class FakeEmbeddingService:
    def __init__(self) -> None:
        self.embedded_texts = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return [[float(len(text)), 1.0] for text in texts]


class FakeVectorStore:
    def __init__(self) -> None:
        self.records = []
        self.indexed_file_hashes = set()

    def upsert_chunks(self, chunks) -> int:
        self.records.extend(chunks)
        return len(chunks)

    def has_source_file_path_hash(self, source_file_path: str, file_hash: str) -> bool:
        return (source_file_path, file_hash) in self.indexed_file_hashes


def test_index_path_chunks_embeds_and_upserts_documents(tmp_path: Path) -> None:
    source_path = tmp_path / "note.md"
    source_path.write_text("alpha beta gamma delta epsilon", encoding="utf-8")
    vector_store = FakeVectorStore()

    result = index_path(
        tmp_path,
        embedding_service=FakeEmbeddingService(),
        vector_store=vector_store,
        chunk_size=3,
    )

    assert result.documents_indexed == 1
    assert result.chunks_indexed == len(vector_store.records)
    assert result.chunks_indexed > 0
    assert vector_store.records[0].embedding == [
        float(len(vector_store.records[0].text)),
        1.0,
    ]
    assert vector_store.records[0].metadata["source_file_path"] == str(
        source_path.resolve()
    )


def test_index_sources_preserves_file_name_metadata(tmp_path: Path) -> None:
    source_path = tmp_path / "hash.md"
    source_path.write_text("alpha beta gamma delta epsilon", encoding="utf-8")
    vector_store = FakeVectorStore()

    result = index_sources(
        [IndexSource(source_path, "lecture.md")],
        embedding_service=FakeEmbeddingService(),
        vector_store=vector_store,
        chunk_size=3,
    )

    assert result.documents_indexed == 1
    assert vector_store.records[0].metadata["file_name"] == "lecture.md"


def test_index_path_skips_unchanged_documents_already_in_store(tmp_path: Path) -> None:
    source_path = tmp_path / "note.md"
    source_path.write_text("alpha beta gamma delta epsilon", encoding="utf-8")
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()
    original_result = index_path(
        source_path,
        embedding_service=embedding_service,
        vector_store=vector_store,
        chunk_size=3,
    )
    indexed_hash = vector_store.records[0].metadata["file_hash"]
    vector_store.indexed_file_hashes.add((str(source_path.resolve()), indexed_hash))
    vector_store.records.clear()
    embedding_service.embedded_texts.clear()

    result = index_path(
        source_path,
        embedding_service=embedding_service,
        vector_store=vector_store,
        chunk_size=3,
    )

    assert original_result.documents_indexed == 1
    assert result.documents_indexed == 0
    assert result.documents_skipped == 1
    assert result.skipped_paths == [str(source_path.resolve())]
    assert result.chunks_indexed == 0
    assert embedding_service.embedded_texts == []
    assert vector_store.records == []


def test_index_path_skips_unchanged_documents_before_parsing(
    tmp_path: Path,
    mocker,
) -> None:
    source_path = tmp_path / "paper.pdf"
    content = b"%PDF fake content"
    source_path.write_bytes(content)
    vector_store = FakeVectorStore()
    vector_store.indexed_file_hashes.add(
        (str(source_path.resolve()), sha256(content).hexdigest())
    )
    load_document = mocker.patch(
        "src.ingestion.loaders.load_document",
        return_value=LoadedDocument(
            source_file_path=str(source_path.resolve()),
            text="parsed content",
            file_type=".pdf",
            file_hash=sha256(content).hexdigest(),
            file_name="paper.pdf",
        ),
    )

    result = index_path(
        source_path,
        embedding_service=FakeEmbeddingService(),
        vector_store=vector_store,
    )

    assert result.documents_indexed == 0
    assert result.documents_skipped == 1
    assert result.skipped_paths == [str(source_path.resolve())]
    assert result.chunks_indexed == 0
    load_document.assert_not_called()


def test_index_path_reports_failed_documents(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"\x80\x81\x82")
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()

    result = index_path(
        image_path,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    assert result.documents_indexed == 0
    assert result.documents_failed == 1
    assert result.failed_paths == [str(image_path.resolve())]
    assert result.chunks_indexed == 0
    assert embedding_service.embedded_texts == []
    assert vector_store.records == []


def test_index_path_does_not_embed_blank_chunks(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.md"
    empty_path.write_text("", encoding="utf-8")
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()

    result = index_path(
        empty_path,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    assert result.documents_indexed == 1
    assert result.chunks_indexed == 0
    assert embedding_service.embedded_texts == []
    assert vector_store.records == []
