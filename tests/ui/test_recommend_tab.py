import inspect
from types import SimpleNamespace

from src.ui.recommend_tab import (
    clear_recommendations,
    create_explainer_llm,
    load_recommendations,
    recommendation_collection_name,
    render_recommend_tab,
    select_recommendation_collection,
    store_recommendations,
)


def test_create_explainer_llm_returns_none_without_openai_key() -> None:
    settings = SimpleNamespace(openai_api_key=None)

    assert create_explainer_llm(settings) is None


def test_create_explainer_llm_uses_openai_settings(mocker) -> None:
    openai_llm = mocker.patch("src.ui.recommend_tab.OpenAI")
    settings = SimpleNamespace(
        openai_api_key="test-api-key",
        openai_base_url="https://example.test/v1",
        llm_model="gpt-5.4-mini",
    )

    llm = create_explainer_llm(settings)

    openai_llm.assert_called_once_with(
        model="gpt-5.4-mini",
        api_key="test-api-key",
        api_base="https://example.test/v1",
        temperature=0.1,
    )
    assert llm == openai_llm.return_value


def test_store_recommendations_keeps_latest_results_in_session_state() -> None:
    session_state = {}
    recommendations = ["recommendation-a"]

    store_recommendations(session_state, recommendations)

    assert session_state["latest_recommendations"] == recommendations


def test_load_recommendations_reads_latest_results_from_session_state() -> None:
    session_state = {"latest_recommendations": ["recommendation-a"]}

    recommendations = load_recommendations(session_state)

    assert recommendations == ["recommendation-a"]


def test_clear_recommendations_removes_displayed_results_and_open_error() -> None:
    session_state = {
        "latest_recommendations": ["recommendation-a"],
        "open_file_error": "Could not open file",
        "other_setting": "kept",
    }

    clear_recommendations(session_state)

    assert "latest_recommendations" not in session_state
    assert "open_file_error" not in session_state
    assert session_state["other_setting"] == "kept"


def test_recommend_tab_always_renders_session_recommendations() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert "recommendations = load_recommendations(st.session_state)" in source
    assert (
        "render_recommendations(recommendations, show_empty_state=submitted)" in source
    )
    assert "if not submitted:\n        return" not in source


def test_recommend_tab_exposes_clear_button_for_displayed_results() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert 'clear_submitted = st.form_submit_button("Clear")' in source
    assert "clear_recommendations(st.session_state)" in source


def test_recommend_tab_exposes_explanation_checkbox() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert 'include_explanations = st.checkbox("Include explanations")' in source
    assert "include_explanations=include_explanations" in source
    assert 'st.button("Explain recommendations"' not in source
    assert "service.explain_recommendations(" not in source
    assert "create_explainer_llm(settings)" in source
    assert "store_recommendations(st.session_state, recommendations)" in source


def test_recommend_tab_exposes_enhance_query_checkbox() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert 'enhance_query = st.checkbox("Enhance query")' in source
    assert "QueryRewriter(llm=llm).rewrite(retrieval_query)" in source
    assert "recommend_for_query(\n                    retrieval_query" in source


def test_recommend_tab_passes_optional_similarity_threshold_to_service() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert "similarity_threshold=similarity_threshold," in source
    assert (
        "if similarity_threshold == 0.0:\n        similarity_threshold = None" in source
    )


def test_recommend_tab_displays_rewritten_query() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert 'st.caption(f"Searched for: {retrieval_query}")' in source
    assert "retrieval_query != query.strip()" in source


def test_recommend_tab_logs_errors_and_shows_success_message() -> None:
    source = inspect.getsource(render_recommend_tab)

    assert 'logger.exception("Recommendation failed.")' in source
    assert 'st.success(f"Found {len(recommendations)} recommendations.")' in source
    assert "render_exception_details(exc)" in source


def test_select_collection_uses_configured_non_empty_collection() -> None:
    collection_name = select_recommendation_collection(
        configured_collection="personal_knowledge",
        collection_counts={
            "personal_knowledge": 3,
            "single_doc_smoke_test": 148,
        },
    )

    assert collection_name == "personal_knowledge"


def test_select_collection_falls_back_to_single_non_empty_collection() -> None:
    collection_name = select_recommendation_collection(
        configured_collection="personal_knowledge",
        collection_counts={
            "personal_knowledge": 0,
            "single_doc_smoke_test": 148,
        },
    )

    assert collection_name == "single_doc_smoke_test"


def test_select_collection_keeps_configured_when_fallback_ambiguous() -> None:
    collection_name = select_recommendation_collection(
        configured_collection="personal_knowledge",
        collection_counts={
            "personal_knowledge": 0,
            "single_doc_smoke_test": 148,
            "other_collection": 4,
        },
    )

    assert collection_name == "personal_knowledge"


def test_recommendation_collection_name_shows_selected_collection_caption(
    tmp_path,
    mocker,
) -> None:
    settings = SimpleNamespace(
        chroma_db_dir=tmp_path / "chroma",
        chroma_collection="personal_knowledge",
    )
    caption = mocker.patch("src.ui.recommend_tab.st.caption")
    mocker.patch(
        "src.ui.recommend_tab.collection_counts_by_name",
        return_value={"personal_knowledge": 3},
    )

    collection_name = recommendation_collection_name(settings)

    assert collection_name == "personal_knowledge"
    caption.assert_called_once_with(
        "Using collection `personal_knowledge` with 3 chunks."
    )
