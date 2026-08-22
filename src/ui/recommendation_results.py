"""Recommendation result rendering."""

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from src.recommendation.reranker import FileRecommendation
from src.ui.file_actions import open_file_from_button

SOURCE_KIND_ICON_BY_KIND = {
    "code": ":material/code:",
    "document": ":material/description:",
}
DEFAULT_SOURCE_KIND_ICON = ":material/insert_drive_file:"


@dataclass(frozen=True)
class FileDisplay:
    """Display values for one recommended file.

    Attributes:
        name: Short filename shown as the recommendation title.
        path: Full source path shown as supporting text.
        icon: Streamlit Material icon token for the file type.
    """

    name: str
    path: str
    icon: str


def render_recommendations(
    recommendations: list[FileRecommendation],
    show_empty_state: bool,
) -> None:
    """Render recommendation results.

    Args:
        recommendations: Ranked file recommendations to display.
        show_empty_state: Whether to show an empty result message.
    """
    if not recommendations:
        if show_empty_state:
            st.info("No recommendations found. Index files first, then try again.")
        return

    for index, recommendation in enumerate(recommendations, start=1):
        file_display = recommendation_file_display(
            recommendation.source_file_path,
            recommendation.source_kind,
            file_name=recommendation_file_name(recommendation),
        )
        details, score, action = st.columns([2, 0.8, 0.8])
        with details:
            st.subheader(f"{index}. {file_display.icon} {file_display.name}")
            st.caption(file_display.path)
            if recommendation.explanation:
                st.info(recommendation.explanation)
        score.metric("Score", f"{recommendation.score:.3f}")
        action.button(
            "Open",
            key=f"open-file-{index}-{recommendation.source_file_path}",
            on_click=open_file_from_button,
            args=(recommendation.source_file_path,),
        )
        for chunk in recommendation.evidence_chunks:
            with st.expander(f"Chunk {chunk.metadata.get('chunk_index', '?')}"):
                st.write(chunk.text)
                st.caption(
                    "Similarity: "
                    f"{chunk.semantic_similarity:.3f} | "
                    f"Type: {chunk.metadata.get('file_type', 'unknown')}"
                )


def recommendation_file_display(
    source_file_path: str,
    source_kind: str,
    file_name: str,
) -> FileDisplay:
    """Build display values for a recommendation source path.

    Args:
        source_file_path: Full source file path from recommendation metadata.
        source_kind: Broad source kind from chunk metadata.
        file_name: User-facing filename to show.

    Returns:
        Short filename and full source path for UI rendering.
    """
    return FileDisplay(
        name=file_name,
        path=source_file_path,
        icon=SOURCE_KIND_ICON_BY_KIND.get(source_kind, DEFAULT_SOURCE_KIND_ICON),
    )


def recommendation_file_name(recommendation: FileRecommendation) -> str:
    """Return the file name for a recommendation.

    Args:
        recommendation: File recommendation with evidence chunk metadata.

    Returns:
        File name stored in metadata, or the source filename as a fallback.
    """
    for chunk in recommendation.evidence_chunks:
        file_name = chunk.metadata["file_name"]
        if isinstance(file_name, str):
            return file_name
    return Path(recommendation.source_file_path).name or recommendation.source_file_path
