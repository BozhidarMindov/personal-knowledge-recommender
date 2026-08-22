import inspect
import runpy
import sys
from pathlib import Path


def test_app_imports_tab_renderers() -> None:
    import app

    source = inspect.getsource(app.main)

    assert "render_recommend_tab(" in source
    assert "render_upload_files_tab(" in source
    assert "render_index_folder_tab(" in source
    assert "similarity_threshold = st.slider(" in source
    assert '"Similarity threshold"' in source
    assert "value=0.0" in source
    assert "similarity_threshold=similarity_threshold," in source
    assert "streamlit_app" not in source


def test_app_imports_when_launched_from_project_root(mocker) -> None:
    project_root = Path(__file__).resolve().parents[2]
    script_path = project_root / "app.py"
    filtered_path = [
        path for path in sys.path if Path(path or ".").resolve() != project_root
    ]
    mocker.patch.object(sys, "path", [str(project_root), *filtered_path])
    sys.modules.pop("app", None)

    runpy.run_path(str(script_path))
