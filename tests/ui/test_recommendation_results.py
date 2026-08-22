import inspect

from src.ui.recommendation_results import (
    recommendation_file_display,
    render_recommendations,
)


def test_recommendation_file_display_uses_name_and_full_path() -> None:
    source_file_path = (
        "C:/Big Data Technologies/Second Semester/Recommender Systems/"
        "personal-knowledge-recommender/docs/smoke_recommend.py"
    )

    display = recommendation_file_display(
        source_file_path,
        "document",
        "smoke_recommend.py",
    )

    assert display.name == "smoke_recommend.py"
    assert display.path == source_file_path
    assert display.icon == ":material/description:"


def test_recommendation_file_display_prefers_file_name() -> None:
    display = recommendation_file_display(
        source_file_path="data/uploads/hash.pdf",
        source_kind="document",
        file_name="lecture.pdf",
    )

    assert display.name == "lecture.pdf"
    assert display.path == "data/uploads/hash.pdf"
    assert display.icon == ":material/description:"


def test_recommendation_file_display_uses_bare_filename() -> None:
    display = recommendation_file_display(
        "notes.md",
        "document",
        "notes.md",
    )

    assert display.name == "notes.md"
    assert display.path == "notes.md"
    assert display.icon == ":material/description:"


def test_recommendation_file_display_uses_source_kind_icon() -> None:
    code_display = recommendation_file_display(
        "snippet.py",
        "code",
        "snippet.py",
    )
    document_display = recommendation_file_display(
        "paper.pdf",
        "document",
        "paper.pdf",
    )

    assert code_display.icon == ":material/code:"
    assert document_display.icon == ":material/description:"


def test_recommendation_file_display_falls_back_for_unknown_source_kind() -> None:
    display = recommendation_file_display(
        "unknown.bin",
        "other",
        "unknown.bin",
    )

    assert display.name == "unknown.bin"
    assert display.path == "unknown.bin"
    assert display.icon == ":material/insert_drive_file:"


def test_render_recommendations_stays_quiet_before_first_query(mocker) -> None:
    from src.ui import recommendation_results

    info = mocker.patch.object(recommendation_results.st, "info")

    render_recommendations([], show_empty_state=False)

    info.assert_not_called()


def test_render_recommendations_shows_empty_state_after_query(mocker) -> None:
    from src.ui import recommendation_results

    info = mocker.patch.object(recommendation_results.st, "info")

    render_recommendations([], show_empty_state=True)

    info.assert_called_once_with(
        "No recommendations found. Index files first, then try again."
    )


def test_render_recommendations_uses_compact_file_display() -> None:
    source = inspect.getsource(render_recommendations)

    assert "details, score, action = st.columns([2, 0.8, 0.8])" in source
    assert "recommendation.source_kind" in source
    assert "file_display.icon" in source
    assert 'st.subheader(f"{index}. {file_display.icon} {file_display.name}")' in source
    assert 'score.metric("Score", f"{recommendation.score:.3f}")' in source


def test_render_recommendations_does_not_return_before_result_loop() -> None:
    source = inspect.getsource(render_recommendations)

    assert "        return\n\n    for index" in source


def test_render_recommendations_shows_embedded_explanation() -> None:
    source = inspect.getsource(render_recommendations)

    assert "recommendation.explanation" in source
    assert "st.info(recommendation.explanation)" in source
