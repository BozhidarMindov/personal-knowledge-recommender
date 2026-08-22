from datetime import datetime, timedelta

import pytest

from src.recommendation.reranker import (
    calculate_early_chunk_score,
    calculate_evidence_strength,
    calculate_recency,
    calculate_semantic_score,
    recommend_retrieved_chunks,
)
from src.recommendation.retrieval import RetrievedChunk


def test_calculate_semantic_score_blends_best_and_average_top_matches() -> None:
    score = calculate_semantic_score(
        [
            _chunk("a.md", "a", 0.9),
            _chunk("a.md", "b", 0.6),
            _chunk("a.md", "c", 0.3),
        ]
    )

    assert score == pytest.approx(0.825)


def test_calculate_evidence_strength_uses_top_match_quality() -> None:
    assert calculate_evidence_strength(
        [
            _chunk("a.md", "a", 0.9),
            _chunk("a.md", "b", 0.6),
            _chunk("a.md", "c", 0.3),
            _chunk("a.md", "d", 0.1),
        ]
    ) == pytest.approx(0.6)


def test_calculate_early_chunk_score_boosts_earlier_chunks() -> None:
    assert calculate_early_chunk_score(_chunk("a.md", "a", 0.9, chunk_index=0)) == 1.0
    assert calculate_early_chunk_score(_chunk("a.md", "b", 0.9, chunk_index=3)) == 0.25


def test_calculate_recency_returns_zero_when_source_file_path_is_missing() -> None:
    chunk = RetrievedChunk(
        id="chunk",
        text="content",
        metadata={"source_file_path": "missing.md"},
        semantic_similarity=0.0,
    )

    assert calculate_recency(chunk) == 0.0


def test_calculate_recency_uses_filesystem_modified_time(tmp_path, mocker) -> None:
    source_path = tmp_path / "note.md"
    source_path.write_text("content", encoding="utf-8")
    now = datetime.now()
    mocker.patch("src.recommendation.reranker.current_datetime", return_value=now)
    modified_at = now - timedelta(days=180)
    timestamp = modified_at.timestamp()
    source_path.touch()
    source_path.stat()
    import os

    os.utime(source_path, (timestamp, timestamp))
    chunk = RetrievedChunk(
        id="chunk",
        text="content",
        metadata={"source_file_path": str(source_path)},
        semantic_similarity=0.0,
    )

    recency = calculate_recency(chunk)

    assert recency == pytest.approx(0.367879, rel=1e-5)


def test_recommend_retrieved_chunks_groups_chunks_by_source_file_path(tmp_path) -> None:
    programming_file = tmp_path / "programming.md"
    programming_file.write_text("content", encoding="utf-8")
    database_file = tmp_path / "database.md"
    database_file.write_text("content", encoding="utf-8")
    chunks = [
        RetrievedChunk(
            id="programming-1",
            text="Programming is about clear behavior.",
            metadata={
                "source_file_path": str(programming_file),
                "file_type": ".md",
                "source_kind": "document",
                "chunk_index": 0,
            },
            semantic_similarity=0.9,
        ),
        RetrievedChunk(
            id="programming-2",
            text="Tests make programming safer.",
            metadata={
                "source_file_path": str(programming_file),
                "file_type": ".md",
                "source_kind": "document",
                "chunk_index": 1,
            },
            semantic_similarity=0.85,
        ),
        RetrievedChunk(
            id="database-1",
            text="Indexes help databases query quickly.",
            metadata={
                "source_file_path": str(database_file),
                "file_type": ".md",
                "source_kind": "document",
                "chunk_index": 0,
            },
            semantic_similarity=0.7,
        ),
    ]

    recommendations = recommend_retrieved_chunks(chunks, top_k=2)

    assert [recommendation.source_file_path for recommendation in recommendations] == [
        str(programming_file),
        str(database_file),
    ]
    assert recommendations[0].score > recommendations[1].score
    assert recommendations[0].source_kind == "document"
    assert [chunk.id for chunk in recommendations[0].evidence_chunks] == [
        "programming-1",
        "programming-2",
    ]


def test_recommend_retrieved_chunks_uses_file_level_evidence_over_file_type(
    tmp_path,
) -> None:
    pdf_file = tmp_path / "single.pdf"
    pdf_file.write_text("content", encoding="utf-8")
    markdown_file = tmp_path / "supported.md"
    markdown_file.write_text("content", encoding="utf-8")
    chunks = [
        _chunk(str(pdf_file), "pdf-1", 0.83, file_type=".pdf", chunk_index=3),
        _chunk(str(markdown_file), "md-1", 0.8, file_type=".md", chunk_index=0),
        _chunk(str(markdown_file), "md-2", 0.79, file_type=".md", chunk_index=1),
        _chunk(str(markdown_file), "md-3", 0.78, file_type=".md", chunk_index=2),
    ]

    recommendations = recommend_retrieved_chunks(chunks, top_k=2)

    assert recommendations[0].source_file_path == str(markdown_file)
    assert recommendations[0].score > recommendations[1].score


def test_recommend_retrieved_chunks_carries_source_kind_from_best_chunk(
    tmp_path,
) -> None:
    source_file_path = tmp_path / "example.py"
    source_file_path.write_text("print('hello')", encoding="utf-8")
    chunks = [
        RetrievedChunk(
            id="code-1",
            text="print('hello')",
            metadata={
                "source_file_path": str(source_file_path),
                "file_type": ".py",
                "source_kind": "code",
                "chunk_index": 0,
            },
            semantic_similarity=0.9,
        )
    ]

    recommendations = recommend_retrieved_chunks(chunks, top_k=1)

    assert recommendations[0].source_kind == "code"


def test_recommend_retrieved_chunks_does_not_use_forgottenness_metadata(
    tmp_path,
) -> None:
    source_file_path = tmp_path / "note.md"
    source_file_path.write_text("content", encoding="utf-8")
    base_metadata = {
        "source_file_path": str(source_file_path),
        "file_type": ".md",
        "source_kind": "document",
        "chunk_index": 0,
    }

    recommendations_without_forgottenness = recommend_retrieved_chunks(
        [RetrievedChunk("chunk", "content", base_metadata, 0.8)]
    )
    recommendations_with_forgottenness = recommend_retrieved_chunks(
        [
            RetrievedChunk(
                "chunk",
                "content",
                {**base_metadata, "forgottenness": 1.0},
                0.8,
            )
        ]
    )

    assert recommendations_with_forgottenness[0].score == pytest.approx(
        recommendations_without_forgottenness[0].score
    )


def _chunk(
    source_file_path: str,
    chunk_id: str,
    similarity: float,
    file_type: str = ".md",
    chunk_index: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        text="content",
        metadata={
            "source_file_path": source_file_path,
            "file_type": file_type,
            "source_kind": "document",
            "chunk_index": chunk_index,
        },
        semantic_similarity=similarity,
    )
