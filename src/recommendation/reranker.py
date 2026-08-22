"""Recommendation reranking."""

from dataclasses import dataclass
from datetime import datetime
from math import exp
from pathlib import Path

from src.recommendation.retrieval import RetrievedChunk
from src.recommendation.scoring import RecommendationSignals, calculate_score


@dataclass(frozen=True)
class FileRecommendation:
    """A file-level recommendation.

    Attributes:
        source_file_path: Recommended source file path.
        source_kind: Broad source type, such as `code` or `document`.
        score: File-level recommendation score.
        evidence_chunks: Top chunks explaining why the file was recommended.
        explanation: Optional LLM-generated explanation.
    """

    source_file_path: str
    source_kind: str
    score: float
    evidence_chunks: list[RetrievedChunk]
    explanation: str | None = None


def recommend_retrieved_chunks(
    chunks: list[RetrievedChunk],
    top_k: int = 5,
) -> list[FileRecommendation]:
    """Recommend files based on retrieved chunks.

    Args:
        chunks: Retrieved chunks to score and group by source file path.
        top_k: Maximum number of file recommendations to return.

    Returns:
        File recommendations sorted from highest to lowest score.
    """
    recommendations = group_chunks_by_file(chunks)
    return sorted(recommendations, key=lambda item: item.score, reverse=True)[:top_k]


def group_chunks_by_file(chunks: list[RetrievedChunk]) -> list[FileRecommendation]:
    """Group retrieved chunks into one scored recommendation per source file.

    Args:
        chunks: Retrieved chunks to group.

    Returns:
        File-level recommendations with top evidence chunks.
    """
    chunks_by_file: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        source_file_path = chunk.metadata.get("source_file_path")
        if not isinstance(source_file_path, str):
            source_file_path = chunk.id
        chunks_by_file.setdefault(source_file_path, []).append(chunk)

    recommendations = []
    for source_file_path, file_chunks in chunks_by_file.items():
        ranked_chunks = sorted(
            file_chunks,
            key=lambda chunk: chunk.semantic_similarity,
            reverse=True,
        )
        best_chunk = ranked_chunks[0]
        signals = RecommendationSignals(
            semantic_score=calculate_semantic_score(ranked_chunks),
            evidence_strength=calculate_evidence_strength(ranked_chunks),
            early_chunk_score=calculate_early_chunk_score(best_chunk),
            recency=calculate_recency(best_chunk),
        )
        recommendations.append(
            FileRecommendation(
                source_file_path=source_file_path,
                source_kind=str(best_chunk.metadata["source_kind"]),
                score=calculate_score(signals),
                evidence_chunks=ranked_chunks[:3],
            )
        )
    return recommendations


def calculate_semantic_score(chunks: list[RetrievedChunk]) -> float:
    """Blend the best and average top similarity for one source file.

    Args:
        chunks: Retrieved chunks from the same source file.

    Returns:
        Semantic score in the range `[0.0, 1.0]`.
    """
    if not chunks:
        return 0.0
    best_similarity = chunks[0].semantic_similarity
    average_similarity = _average_top_similarity(chunks)
    return 0.75 * best_similarity + 0.25 * average_similarity


def calculate_evidence_strength(chunks: list[RetrievedChunk]) -> float:
    """Calculate support from consistently strong source-file matches.

    Args:
        chunks: Retrieved chunks from the same source file, sorted by similarity.

    Returns:
        Evidence strength in the range `[0.0, 1.0]`.
    """
    return _average_top_similarity(chunks)


def calculate_early_chunk_score(chunk: RetrievedChunk) -> float:
    """Calculate a small boost for earlier chunks in a source file.

    Args:
        chunk: Retrieved chunk containing `chunk_index` metadata.

    Returns:
        Early chunk score in the range `(0.0, 1.0]`.
    """
    chunk_index = chunk.metadata.get("chunk_index", 0.0)
    if not isinstance(chunk_index, int | float):
        chunk_index = 0.0
    return 1.0 / (1.0 + max(chunk_index, 0.0))


def calculate_recency(chunk: RetrievedChunk) -> float:
    """Calculate recency from the source file's modified time.

    Args:
        chunk: Retrieved chunk containing `source_file_path` metadata.

    Returns:
        Exponential recency score, or `0.0` when the source file is missing.
    """
    source_file_path = chunk.metadata.get("source_file_path")
    if not isinstance(source_file_path, str):
        return 0.0

    path = Path(source_file_path)
    if not path.exists():
        return 0.0

    current_time = current_datetime()
    modified_at = datetime.fromtimestamp(path.stat().st_mtime)
    days_old = max((current_time - modified_at).total_seconds() / 86_400, 0.0)
    return exp(-days_old / 180)


def current_datetime() -> datetime:
    """Return the current local datetime.

    Returns:
        Current local datetime.
    """
    return datetime.now()


def _average_top_similarity(chunks: list[RetrievedChunk]) -> float:
    """Average similarity for the top three chunks.

    Args:
        chunks: Retrieved chunks sorted by semantic similarity.

    Returns:
        Average similarity for up to three chunks, or `0.0` when empty.
    """
    top_chunks = chunks[:3]
    if not top_chunks:
        return 0.0
    return sum(chunk.semantic_similarity for chunk in top_chunks) / len(top_chunks)
