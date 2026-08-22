from src.recommendation.recommendation_explainer import (
    RecommendationExplainer,
    _parse_explanations,
)
from src.recommendation.reranker import FileRecommendation
from src.recommendation.retrieval import RetrievedChunk


class FakeLlm:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


def test_recommendation_explainer_attaches_one_explanation_per_file() -> None:
    llm = FakeLlm('["database.md explains vector storage."]')
    explainer = RecommendationExplainer(llm=llm)

    recommendations = explainer.explain(
        query="vector databases",
        recommendations=[_recommendation()],
    )

    assert recommendations[0].explanation == "database.md explains vector storage."
    assert "vector databases" in llm.prompts[0]
    assert "database.md" in llm.prompts[0]
    assert "chunk-a" in llm.prompts[0]


def test_recommendation_explainer_limits_chunks_and_text_in_prompt() -> None:
    llm = FakeLlm('["database.md matches the query."]')
    explainer = RecommendationExplainer(
        llm=llm,
        max_chunks_per_file=2,
        max_chunk_chars=12,
    )
    recommendation = _recommendation(
        chunks=[
            _chunk("chunk-a", "first chunk has long text"),
            _chunk("chunk-b", "second chunk has long text"),
            _chunk("chunk-c", "third chunk should not be sent"),
        ]
    )

    explainer.explain("vector databases", [recommendation])

    prompt = llm.prompts[0]
    assert "first chu..." in prompt
    assert "second ch..." in prompt
    assert "chunk-c" not in prompt
    assert "third chunk should not be sent" not in prompt


def test_recommendation_explainer_uses_fallback_when_llm_is_missing() -> None:
    explainer = RecommendationExplainer(llm=None)

    recommendations = explainer.explain("vector databases", [_recommendation()])

    assert recommendations[0].explanation == (
        "No LLM is configured to explain this recommendation."
    )


class FailingLlm:
    def complete(self, prompt: str) -> str:
        raise RuntimeError("llm unavailable")


def test_recommendation_explainer_fails_soft_when_llm_call_raises() -> None:
    explainer = RecommendationExplainer(llm=FailingLlm())

    recommendations = explainer.explain("vector databases", [_recommendation()])

    assert recommendations[0].explanation == (
        "No aligned explanation was returned for this recommendation."
    )


def test_parse_explanations_extracts_json_array_from_wrapped_response() -> None:
    response = """Here are the explanations:
```json
["first source reason", "second source reason"]
```"""

    explanations = _parse_explanations(response, expected_count=2)

    assert explanations == ["first source reason", "second source reason"]


def test_parse_explanations_pads_missing_items() -> None:
    explanations = _parse_explanations('["first file reason"]', expected_count=2)

    assert explanations == [
        "first file reason",
        "No aligned explanation was returned for this recommendation.",
    ]


def _recommendation(
    chunks: list[RetrievedChunk] | None = None,
) -> FileRecommendation:
    return FileRecommendation(
        source_file_path="database.md",
        source_kind="document",
        score=0.91,
        evidence_chunks=chunks
        or [_chunk("chunk-a", "Vector databases store embeddings.")],
    )


def _chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        text=text,
        metadata={
            "source_file_path": "database.md",
            "file_name": "database.md",
            "file_type": ".md",
            "source_kind": "document",
            "chunk_index": 0,
        },
        semantic_similarity=0.9,
    )
