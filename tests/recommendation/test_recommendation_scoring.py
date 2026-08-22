import pytest

from src.recommendation.scoring import RecommendationSignals, calculate_score


def test_calculate_score_excludes_forgottenness() -> None:
    signals = RecommendationSignals(
        semantic_score=0.8,
        evidence_strength=0.5,
        early_chunk_score=0.25,
        recency=0.25,
    )

    score = calculate_score(signals)

    assert score == pytest.approx(0.72)
