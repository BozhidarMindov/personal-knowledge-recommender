from src.recommendation.recommendation_service import RecommendationService
from src.recommendation.retrieval import RetrievedChunk


class FakeEmbeddingService:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        assert texts == ["vector databases"]
        return [[0.1, 0.2, 0.3]]


class FakeVectorStore:
    def query_similar(
        self,
        embedding: list[float],
        top_k: int,
        similarity_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        assert embedding == [0.1, 0.2, 0.3]
        assert top_k == 3
        assert similarity_threshold == 0.25
        return [
            RetrievedChunk(
                id="chunk-a",
                text="Vector databases store embeddings.",
                metadata={
                    "source_file_path": "database.md",
                    "file_type": ".md",
                    "source_kind": "document",
                    "chunk_index": 0,
                },
                semantic_similarity=0.9,
            ),
            RetrievedChunk(
                id="chunk-b",
                text="Search systems compare vector distances.",
                metadata={
                    "source_file_path": "search.md",
                    "file_type": ".md",
                    "source_kind": "document",
                    "chunk_index": 0,
                },
                semantic_similarity=0.75,
            ),
        ]


def test_recommendation_service_retrieves_and_reranks_files() -> None:
    service = RecommendationService(
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
    )

    recommendations = service.recommend_for_query(
        "vector databases",
        retrieval_top_k=3,
        recommendation_top_k=1,
        similarity_threshold=0.25,
    )

    assert len(recommendations) == 1
    assert recommendations[0].source_file_path == "database.md"
    assert recommendations[0].evidence_chunks[0].id == "chunk-a"


class FakeLlm:
    def complete(self, prompt: str) -> str:
        assert "vector databases" in prompt
        assert "database.md" in prompt
        return '["database.md matches the current context."]'


def test_recommendation_service_can_include_explanations() -> None:
    service = RecommendationService(
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
        llm=FakeLlm(),
    )
    recommendations = service.recommend_for_query(
        "vector databases",
        retrieval_top_k=3,
        recommendation_top_k=1,
        similarity_threshold=0.25,
        include_explanations=True,
    )

    assert recommendations[0].source_file_path == "database.md"
    assert recommendations[0].explanation == (
        "database.md matches the current context."
    )
