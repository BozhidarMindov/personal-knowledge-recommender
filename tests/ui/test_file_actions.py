from src.ui.file_actions import open_file_location


def test_open_file_location_uses_windows_explorer_select(tmp_path, mocker) -> None:
    file_path = tmp_path / "notes.md"
    popen = mocker.patch("src.ui.file_actions.subprocess.Popen")
    mocker.patch("src.ui.file_actions.platform.system", return_value="Windows")

    opened = open_file_location(file_path)

    assert opened is True
    popen.assert_called_once_with(["explorer", "/select,", str(file_path)])


def test_open_file_location_uses_macos_reveal(tmp_path, mocker) -> None:
    file_path = tmp_path / "notes.md"
    popen = mocker.patch("src.ui.file_actions.subprocess.Popen")
    mocker.patch("src.ui.file_actions.platform.system", return_value="Darwin")

    opened = open_file_location(file_path)

    assert opened is True
    popen.assert_called_once_with(["open", "-R", str(file_path)])


def test_open_file_location_uses_linux_parent_directory(tmp_path, mocker) -> None:
    file_path = tmp_path / "notes.md"
    popen = mocker.patch("src.ui.file_actions.subprocess.Popen")
    mocker.patch("src.ui.file_actions.platform.system", return_value="Linux")

    opened = open_file_location(file_path)

    assert opened is True
    popen.assert_called_once_with(["xdg-open", str(file_path.parent)])


def test_open_file_location_returns_false_when_command_fails(tmp_path, mocker) -> None:
    file_path = tmp_path / "notes.md"
    mocker.patch("src.ui.file_actions.platform.system", return_value="Windows")
    mocker.patch("src.ui.file_actions.subprocess.Popen", side_effect=OSError)

    assert open_file_location(file_path) is False
