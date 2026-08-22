"""Recommendation tab rendering."""

import logging
from pathlib import Path

import chromadb
import streamlit as st
from llama_index.llms.openai import OpenAI

from src.config import Settings
from src.ingestion.embeddings import OpenAIEmbeddingService
from src.recommendation.query_rewriter import QueryRewriter
from src.recommendation.recommendation_service import RecommendationService
from src.recommendation.reranker import FileRecommendation
from src.storage.chroma import ChromaVectorStore
from src.ui.dialogs import render_exception_details
from src.ui.recommendation_results import render_recommendations

logger = logging.getLogger(__name__)


def render_recommend_tab(
    settings: Settings,
    retrieval_top_k: int,
    recommendation_top_k: int,
    similarity_threshold: float,
) -> None:
    """Render recommendation controls and results.

    Args:
        settings: Application settings for storage and embedding defaults.
        retrieval_top_k: Maximum chunks to retrieve before reranking.
        recommendation_top_k: Maximum file recommendations to return.
        similarity_threshold: Minimum semantic similarity, or `0.0` to disable.
    """
    with st.form("recommend-form"):
        query = st.text_area("Query", height=160)
        enhance_query = st.checkbox("Enhance query")
        include_explanations = st.checkbox("Include explanations")
        submitted = st.form_submit_button("Recommend")
        clear_submitted = st.form_submit_button("Clear")

    if similarity_threshold == 0.0:
        similarity_threshold = None

    recommendations = load_recommendations(st.session_state)

    if clear_submitted:
        clear_recommendations(st.session_state)
        recommendations = []

    if submitted:
        if not query.strip():
            st.warning("Enter a query before requesting recommendations.")
            render_recommendations(recommendations, show_empty_state=False)
            return

        needs_llm = include_explanations or enhance_query
        llm = create_explainer_llm(settings) if needs_llm else None
        if needs_llm and llm is None:
            st.warning("Set OPENAI_API_KEY to enhance queries or include explanations.")
            render_recommendations(recommendations, show_empty_state=False)
            return

        retrieval_query = query.strip()
        if enhance_query:
            retrieval_query = QueryRewriter(llm=llm).rewrite(retrieval_query)

        service = RecommendationService(
            embedding_service=OpenAIEmbeddingService(model=settings.embedding_model),
            vector_store=ChromaVectorStore(
                persist_directory=settings.chroma_db_dir,
                collection_name=recommendation_collection_name(settings),
            ),
            llm=llm,
        )

        with st.spinner("Retrieving"):
            try:
                recommendations = service.recommend_for_query(
                    retrieval_query,
                    retrieval_top_k=retrieval_top_k,
                    recommendation_top_k=recommendation_top_k,
                    similarity_threshold=similarity_threshold,
                    include_explanations=include_explanations,
                )
                store_recommendations(st.session_state, recommendations)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Recommendation failed.")
                st.error(f"Recommendation failed: {exc}")
                render_exception_details(exc)
                return
        if retrieval_query != query.strip():
            st.caption(f"Searched for: {retrieval_query}")
        st.success(f"Found {len(recommendations)} recommendations.")

    open_file_error = st.session_state.get("open_file_error")
    if open_file_error:
        st.warning(open_file_error)

    render_recommendations(recommendations, show_empty_state=submitted)


def create_explainer_llm(settings: Settings):
    """Create the LLM used by the recommendation explainer.

    Args:
        settings: Application settings containing OpenAI configuration.

    Returns:
        Configured LlamaIndex OpenAI LLM, or `None` when no API key is set.
    """
    if not settings.openai_api_key:
        return None

    return OpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        api_base=settings.openai_base_url,
        temperature=0.1,
    )


def store_recommendations(
    session_state,
    recommendations: list[FileRecommendation],
) -> None:
    """Store latest recommendations across Streamlit reruns.

    Args:
        session_state: Streamlit session state or compatible mapping.
        recommendations: Latest recommendation results.
    """
    session_state["latest_recommendations"] = recommendations


def load_recommendations(session_state) -> list[FileRecommendation]:
    """Load latest recommendations from Streamlit session state.

    Args:
        session_state: Streamlit session state or compatible mapping.

    Returns:
        Latest recommendations, or an empty list when none have been run.
    """
    return session_state.get("latest_recommendations", [])


def clear_recommendations(session_state) -> None:
    """Clear displayed recommendation state.

    Args:
        session_state: Streamlit session state or compatible mapping.
    """
    session_state.pop("latest_recommendations", None)
    session_state.pop("open_file_error", None)


def recommendation_collection_name(settings: Settings) -> str:
    """Resolve the collection to use for recommendations.

    Args:
        settings: Application settings containing Chroma defaults.

    Returns:
        Configured collection name, or a single non-empty existing collection when
        the configured collection is empty.
    """
    collection_counts = collection_counts_by_name(settings.chroma_db_dir)
    collection_name = select_recommendation_collection(
        configured_collection=settings.chroma_collection,
        collection_counts=collection_counts,
    )
    collection_count = collection_counts.get(collection_name, 0)
    st.caption(f"Using collection `{collection_name}` with {collection_count} chunks.")
    return collection_name


def collection_counts_by_name(chroma_db_dir: Path) -> dict[str, int]:
    """Read Chroma collection counts from a local persistence directory.

    Args:
        chroma_db_dir: Chroma persistence directory.

    Returns:
        Mapping from collection name to stored record count.
    """
    client = chromadb.PersistentClient(path=str(chroma_db_dir))
    return {
        collection.name: collection.count() for collection in client.list_collections()
    }


def select_recommendation_collection(
    configured_collection: str,
    collection_counts: dict[str, int],
) -> str:
    """Choose the collection used for recommendations.

    Args:
        configured_collection: Collection configured in settings.
        collection_counts: Available collection counts keyed by collection name.

    Returns:
        The configured collection when it has data. If it is empty and exactly one
        other collection has data, returns that non-empty collection.
    """
    if collection_counts.get(configured_collection, 0) > 0:
        return configured_collection

    non_empty_collections = [
        collection_name
        for collection_name, count in collection_counts.items()
        if count > 0
    ]
    if len(non_empty_collections) == 1:
        return non_empty_collections[0]
    return configured_collection
