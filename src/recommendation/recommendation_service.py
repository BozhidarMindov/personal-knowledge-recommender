"""Recommendation service orchestration."""

from typing import Any

from src.recommendation.recommendation_explainer import RecommendationExplainer
from src.recommendation.reranker import FileRecommendation, recommend_retrieved_chunks
from src.recommendation.retrieval import retrieve_relevant_chunks


class RecommendationService:
    """Expose recommendation workflows to interfaces."""

    def __init__(
        self,
        embedding_service: Any,
        vector_store: Any,
        llm: Any | None = None,
    ) -> None:
        """Initialize the recommendation service.

        Args:
            embedding_service: Service with an `embed_texts` method.
            vector_store: Store with a `query_similar` method.
            llm: Optional provider-agnostic LLM used for explanations.
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.recommendation_explainer = RecommendationExplainer(llm=llm)

    def recommend_for_query(
        self,
        query: str,
        retrieval_top_k: int = 10,
        recommendation_top_k: int = 5,
        similarity_threshold: float | None = None,
        include_explanations: bool = False,
    ) -> list[FileRecommendation]:
        """Recommend files for a query.

        Args:
            query: User query or context to match against indexed knowledge.
            retrieval_top_k: Maximum chunks to retrieve before reranking.
            recommendation_top_k: Maximum file recommendations to return.
            similarity_threshold: Optional minimum semantic similarity.
            include_explanations: Whether to attach LLM-generated explanations.

        Returns:
            File recommendations sorted from highest to lowest score.
        """
        chunks = retrieve_relevant_chunks(
            query,
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
            top_k=retrieval_top_k,
            similarity_threshold=similarity_threshold,
        )
        recommendations = recommend_retrieved_chunks(
            chunks,
            top_k=recommendation_top_k,
        )
        if not include_explanations:
            return recommendations
        return self.recommendation_explainer.explain(query, recommendations)
