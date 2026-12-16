"""Backwards-compatibility and migration tests for the speakkkk -> murmur rename."""

from __future__ import annotations

import json

import pytest

from murmur import autostart
from murmur.config import ConfigStore, config_dir


class FakeKey:
    def __init__(self, store, path):
        self.store, self.path = store, path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWinreg:
    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self):
        self.keys: dict[tuple, dict] = {}

    def OpenKey(self, root, path, reserved=0, access=0):
        if (root, path) not in self.keys:
            raise FileNotFoundError(path)
        return FakeKey(self.keys[(root, path)], (root, path))

    def CreateKeyEx(self, root, path, reserved=0, access=0):
        return FakeKey(self.keys.setdefault((root, path), {}), (root, path))

    def QueryValueEx(self, key, name):
        if name not in key.store:
            raise FileNotFoundError(name)
        return key.store[name], self.REG_SZ

    def SetValueEx(self, key, name, reserved, typ, value):
        assert typ == self.REG_SZ
        key.store[name] = value

    def DeleteValue(self, key, name):
        if name not in key.store:
            raise FileNotFoundError(name)
        del key.store[name]


@pytest.fixture
def reg(monkeypatch):
    fake = FakeWinreg()
    monkeypatch.setattr(autostart, "winreg", fake)
    return fake


def test_settings_migrated_when_new_dir_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("MURMUR_HOME", raising=False)
    monkeypatch.delenv("SPEAKKKK_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))

    legacy = tmp_path / "speakkkk"
    legacy.mkdir()
    (legacy / "config.json").write_text(json.dumps({"hotkey": "f9"}), encoding="utf-8")
    (legacy / "history.jsonl").write_text('{"id":"1","text":"hi"}\n', encoding="utf-8")

    new_dir = config_dir()
    assert new_dir == tmp_path / "murmur"
    assert json.loads((new_dir / "config.json").read_text(encoding="utf-8")) == {"hotkey": "f9"}
    assert (new_dir / "history.jsonl").read_text(encoding="utf-8") == '{"id":"1","text":"hi"}\n'
    assert legacy.exists()


def test_settings_not_copied_when_new_dir_exists(tmp_path, monkeypatch):
    monkeypatch.delenv("MURMUR_HOME", raising=False)
    monkeypatch.delenv("SPEAKKKK_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))

    legacy = tmp_path / "speakkkk"
    legacy.mkdir()
    (legacy / "config.json").write_text(json.dumps({"hotkey": "f9"}), encoding="utf-8")

    existing = tmp_path / "murmur"
    existing.mkdir()
    (existing / "config.json").write_text(json.dumps({"hotkey": "f8"}), encoding="utf-8")

    new_dir = config_dir()
    assert new_dir == existing
    assert json.loads((new_dir / "config.json").read_text(encoding="utf-8")) == {"hotkey": "f8"}


def test_home_env_fallback_and_precedence(tmp_path, monkeypatch):
    legacy_home = tmp_path / "legacy-home"
    new_home = tmp_path / "new-home"

    monkeypatch.delenv("MURMUR_HOME", raising=False)
    monkeypatch.setenv("SPEAKKKK_HOME", str(legacy_home))
    assert config_dir() == legacy_home

    monkeypatch.setenv("MURMUR_HOME", str(new_home))
    assert config_dir() == new_home


def test_env_overrides_legacy_and_precedence(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"hotkey": "ctrl+alt+space", "model": "tiny.en"}), encoding="utf-8")

    monkeypatch.delenv("MURMUR_HOTKEY", raising=False)
    monkeypatch.delenv("MURMUR_MODEL", raising=False)
    monkeypatch.setenv("SPEAKKKK_HOTKEY", "f9")
    monkeypatch.setenv("SPEAKKKK_MODEL", "base.en")
    store = ConfigStore.load(cfg_file)
    assert store.cfg.hotkey == "f9"
    assert store.cfg.model == "base.en"

    monkeypatch.setenv("MURMUR_HOTKEY", "f10")
    monkeypatch.setenv("MURMUR_MODEL", "small.en")
    store2 = ConfigStore.load(cfg_file)
    assert store2.cfg.hotkey == "f10"
    assert store2.cfg.model == "small.en"


def test_autostart_migrate_legacy(reg, monkeypatch):
    monkeypatch.setattr(autostart, "command", lambda: '"C:\\py\\pythonw.exe" -m murmur')
    assert autostart.migrate_legacy() is False

    reg.keys[("HKCU", autostart.RUN_KEY)] = {"speakkkk": '"C:\\old\\pythonw.exe" "run.py"', "Other": "keep"}
    assert autostart.migrate_legacy() is True
    values = reg.keys[("HKCU", autostart.RUN_KEY)]
    assert "speakkkk" not in values
    assert values["murmur"] == '"C:\\py\\pythonw.exe" -m murmur'
    assert values["Other"] == "keep"


def test_autostart_set_enabled_cleans_legacy(reg, monkeypatch):
    monkeypatch.setattr(autostart, "command", lambda: '"C:\\py\\pythonw.exe" -m murmur')
    reg.keys[("HKCU", autostart.RUN_KEY)] = {"speakkkk": "old"}
    autostart.set_enabled(True)
    values = reg.keys[("HKCU", autostart.RUN_KEY)]
    assert "speakkkk" not in values
    assert values["murmur"] == '"C:\\py\\pythonw.exe" -m murmur'

    reg.keys[("HKCU", autostart.RUN_KEY)]["speakkkk"] = "stale"
    autostart.set_enabled(False)
    values = reg.keys[("HKCU", autostart.RUN_KEY)]
    assert "speakkkk" not in values
    assert "murmur" not in values
