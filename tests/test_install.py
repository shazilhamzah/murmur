"""install.py: hotkey + start-at-login + desktop shortcut, with registry and shell faked."""

from __future__ import annotations

import json

import pytest

from speakkkk import install


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEAKKKK_HOME", str(tmp_path / "home"))
    state = {"autostart": False, "shortcuts": []}
    monkeypatch.setattr(install.autostart, "set_enabled", lambda on: state.update(autostart=on))
    monkeypatch.setattr(install.autostart, "registered_command", lambda: '"pythonw.exe" "run.py"')
    monkeypatch.setattr(install, "create_shortcut", lambda path=None: state["shortcuts"].append(1) or tmp_path / "s.lnk")
    monkeypatch.setattr(install, "shortcut_path", lambda: tmp_path / "s.lnk")
    return state, tmp_path


def _config(tmp_path):
    return json.loads((tmp_path / "home" / "config.json").read_text(encoding="utf-8"))


def test_install_sets_hotkey_autostart_and_shortcut(fakes):
    state, tmp = fakes
    lines = install.install(hotkey="pgdn+right arrow")
    cfg = _config(tmp)
    assert cfg["hotkey"] == "page down+right"
    assert cfg["start_with_windows"] is True
    assert state["autostart"] is True and state["shortcuts"] == [1]
    assert any("PgDn+→" in line for line in lines)


def test_install_without_hotkey_keeps_existing(fakes):
    _state, tmp = fakes
    install.install()
    assert _config(tmp)["hotkey"] == "ctrl+alt+space"


def test_install_rejects_bad_hotkey_before_changing_anything(fakes):
    state, tmp = fakes
    with pytest.raises(ValueError):
        install.install(hotkey="esc")
    assert state["autostart"] is False and state["shortcuts"] == []


def test_uninstall(fakes):
    state, tmp = fakes
    (tmp / "s.lnk").write_text("x")
    install.install()
    install.uninstall()
    assert state["autostart"] is False
    assert not (tmp / "s.lnk").exists()
    assert _config(tmp)["start_with_windows"] is False


def test_launch_target_opens_settings_without_console(monkeypatch):
    monkeypatch.setattr(install.autostart, "command", lambda: r'"C:\Py\pythonw.exe" "C:\app\run.py"')
    exe, args, _workdir = install._launch_target()
    assert exe == r"C:\Py\pythonw.exe"
    assert args == r'"C:\app\run.py" --settings'
    monkeypatch.setattr(install.autostart, "command", lambda: r'"C:\Py\pythonw.exe" -m speakkkk')
    assert install._launch_target()[1] == "-m speakkkk --settings"


def test_app_icon_sizes(tmp_path):
    from PIL import Image

    from speakkkk.icons import APP_ICON_SIZES, save_app_ico

    path = tmp_path / "a.ico"
    save_app_ico(path)
    with Image.open(path) as ico:
        assert set(ico.info["sizes"]) == {(s, s) for s in APP_ICON_SIZES}
