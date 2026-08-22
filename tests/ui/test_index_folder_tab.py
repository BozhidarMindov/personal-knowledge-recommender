import inspect

from src.ui.index_folder_tab import render_index_folder_tab


def test_index_folder_tab_requires_absolute_existing_folder() -> None:
    source = inspect.getsource(render_index_folder_tab)

    assert "Path(folder_path_input.strip())" in source
    assert "folder_path.is_absolute()" in source
    assert "folder_path.exists()" in source
    assert "folder_path.is_dir()" in source
    assert "index_paths(" in source
