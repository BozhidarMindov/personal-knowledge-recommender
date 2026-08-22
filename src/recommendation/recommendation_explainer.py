"""LLM explanations for deterministic recommendations."""

import json
import logging
from dataclasses import replace
from typing import Any

from src.recommendation.llm import CompletionLlm
from src.recommendation.reranker import FileRecommendation

MAX_EXPLANATION_CHARACTERS = 450
MISSING_LLM_EXPLANATION = "No LLM is configured to explain this recommendation."
MISSING_ALIGNED_EXPLANATION = (
    "No aligned explanation was returned for this recommendation."
)
logger = logging.getLogger(__name__)


class RecommendationExplainer:
    """Generate short LLM explanations for ranked file recommendations."""

    def __init__(
        self,
        llm: CompletionLlm | None,
        max_chunks_per_file: int = 2,
        max_chunk_chars: int = 900,
    ) -> None:
        """Initialize the recommendation explainer.

        Args:
            llm: Provider-agnostic LLM object with a `complete` method.
            max_chunks_per_file: Maximum evidence chunks included per file.
            max_chunk_chars: Maximum text characters included per evidence chunk.
        """
        self.llm = llm
        self.max_chunks_per_file = max_chunks_per_file
        self.max_chunk_chars = max_chunk_chars

    def explain(
        self,
        query: str,
        recommendations: list[FileRecommendation],
    ) -> list[FileRecommendation]:
        """Attach one short explanation to each recommendation.

        Args:
            query: User query used to retrieve the recommendations.
            recommendations: Already ranked file recommendations.

        Returns:
            Recommendations with explanation strings attached.
        """
        if not recommendations:
            return []

        if self.llm is None:
            return [
                replace(recommendation, explanation=MISSING_LLM_EXPLANATION)
                for recommendation in recommendations
            ]

        prompt = self._build_prompt(query, recommendations)
        try:
            response = self.llm.complete(prompt)
        except Exception as exc:
            logger.warning(f"Recommendation explanation failed: {exc}")
            return [
                replace(recommendation, explanation=MISSING_ALIGNED_EXPLANATION)
                for recommendation in recommendations
            ]
        text = getattr(response, "text", None)
        response_text = text if isinstance(text, str) else str(response)
        explanations = _parse_explanations(
            response_text,
            len(recommendations),
        )
        return [
            replace(recommendation, explanation=explanation)
            for recommendation, explanation in zip(
                recommendations,
                explanations,
                strict=True,
            )
        ]

    def _build_prompt(
        self,
        query: str,
        recommendations: list[FileRecommendation],
    ) -> str:
        """Build compact explanation context for the LLM.

        Args:
            query: User query used to retrieve the recommendations.
            recommendations: Already ranked file recommendations.

        Returns:
            Prompt containing compact ranked recommendation context.
        """
        context = [
            self._serialize_recommendation(recommendation)
            for recommendation in recommendations
        ]
        return (
            "Explain why each ranked personal knowledge file matches the query. "
            "Do not invent sources. Do not change scores or ranking. Return only "
            "a JSON array of short strings in the same order as the ranked files.\n\n"
            f"Query: {query}\n\n"
            f"Ranked files:\n{json.dumps(context, ensure_ascii=True, indent=2)}"
        )

    def _serialize_recommendation(
        self,
        recommendation: FileRecommendation,
    ) -> dict[str, Any]:
        """Serialize one recommendation with capped evidence context.

        Args:
            recommendation: File recommendation to serialize.

        Returns:
            JSON-like recommendation context for prompting.
        """
        return {
            "source_file_path": recommendation.source_file_path,
            "source_kind": recommendation.source_kind,
            "score": recommendation.score,
            "evidence_chunks": [
                {
                    "id": chunk.id,
                    "text": (
                        chunk.text
                        if len(chunk.text) <= self.max_chunk_chars
                        else (
                            f"{chunk.text[: max(self.max_chunk_chars - 3, 0)].rstrip()}"
                            f"..."
                        )
                    ),
                    "chunk_index": chunk.metadata.get("chunk_index"),
                    "semantic_similarity": chunk.semantic_similarity,
                }
                for chunk in recommendation.evidence_chunks[: self.max_chunks_per_file]
            ],
        }


def _parse_explanations(response: str, expected_count: int) -> list[str]:
    """Parse LLM output into one explanation per recommendation.

    Args:
        response: Raw LLM response, preferably a JSON array of strings.
        expected_count: Number of explanations expected.

    Returns:
        Explanation strings aligned to recommendation order.
    """
    parsed = _load_json_array(response)

    if isinstance(parsed, list):
        explanations = [
            _clean_explanation(item) for item in parsed if isinstance(item, str)
        ]
        if len(explanations) == expected_count:
            return explanations
        if len(explanations) > expected_count:
            return explanations[:expected_count]
        if explanations:
            missing_count = expected_count - len(explanations)
            return explanations + [MISSING_ALIGNED_EXPLANATION] * missing_count

    return [MISSING_ALIGNED_EXPLANATION for _ in range(expected_count)]


def _clean_explanation(explanation: str) -> str:
    """Normalize an explanation for display.

    Args:
        explanation: Raw explanation text from the LLM.

    Returns:
        Stripped explanation capped to a display-safe length.
    """
    stripped = " ".join(explanation.split())
    if len(stripped) <= MAX_EXPLANATION_CHARACTERS:
        return stripped
    return f"{stripped[: MAX_EXPLANATION_CHARACTERS - 3].rstrip()}..."


def _load_json_array(response: str):
    """Load a JSON array from raw or wrapped LLM output.

    Args:
        response: Raw response that may include prose or markdown fences.

    Returns:
        Parsed JSON value, or `None` when no valid array is found.
    """
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass

    array_start = response.find("[")
    array_end = response.rfind("]")
    if array_start == -1 or array_end == -1 or array_end <= array_start:
        return None

    try:
        return json.loads(response[array_start : array_end + 1])
    except json.JSONDecodeError:
        return None
