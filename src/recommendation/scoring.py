"""Deterministic recommendation scoring."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RecommendationSignals:
    """Signals used to score a recommendation candidate.

    Attributes:
        semantic_score: Blended similarity score for the source file.
        evidence_strength: Boost from consistently strong source-file matches.
        early_chunk_score: Small boost for earlier chunks in a file.
        recency: Small boost for recently added or updated content.
    """

    semantic_score: float
    evidence_strength: float = 0.0
    early_chunk_score: float = 0.0
    recency: float = 0.0


def calculate_score(signals: RecommendationSignals) -> float:
    """Calculate a weighted recommendation score.

    Args:
        signals: Recommendation signals for one candidate.

    Returns:
        Weighted score using metadata-only recommendation signals.
    """
    return (
        0.80 * signals.semantic_score
        + 0.12 * signals.evidence_strength
        + 0.05 * signals.early_chunk_score
        + 0.03 * signals.recency
    )
