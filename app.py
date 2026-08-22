"""Streamlit application entrypoint."""

import streamlit as st

from src.config import load_settings
from src.ui.index_folder_tab import render_index_folder_tab
from src.ui.recommend_tab import render_recommend_tab
from src.ui.upload_tab import render_upload_files_tab


def main() -> None:
    """Run the Streamlit application."""
    settings = load_settings()

    st.set_page_config(
        page_title="Personal Knowledge Recommender",
        layout="wide",
    )

    st.title("Personal Knowledge Recommender")

    with st.sidebar:
        st.header("Settings")
        retrieval_top_k = st.slider("Retrieved chunks", 1, 50, 10)
        recommendation_top_k = st.slider("Recommendations", 1, 20, 5)
        similarity_threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )

    recommend_tab, upload_files_tab, index_folder_tab = st.tabs(
        ["Recommend", "Upload files", "Index folder"]
    )

    with recommend_tab:
        render_recommend_tab(
            settings=settings,
            retrieval_top_k=retrieval_top_k,
            recommendation_top_k=recommendation_top_k,
            similarity_threshold=similarity_threshold,
        )

    with upload_files_tab:
        render_upload_files_tab(settings=settings)

    with index_folder_tab:
        render_index_folder_tab(settings=settings)


if __name__ == "__main__":
    main()
