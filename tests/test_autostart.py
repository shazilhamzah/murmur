import sys

import pytest

from speakkkk import autostart


class FakeKey:
    def __init__(self, store, path):
        self.store, self.path = store, path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWinreg:
    """In-memory stand-in for the parts of winreg that autostart uses."""
    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self):
        self.keys: dict[tuple, dict] = {}
        self.calls = []

    def OpenKey(self, root, path, reserved=0, access=0):
        self.calls.append(("OpenKey", root, path))
        if (root, path) not in self.keys:
            raise FileNotFoundError(path)
        return FakeKey(self.keys[(root, path)], (root, path))

    def CreateKeyEx(self, root, path, reserved=0, access=0):
        self.calls.append(("CreateKeyEx", root, path))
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


def run_values(fake):
    return fake.keys.get(("HKCU", autostart.RUN_KEY), {})


def test_enable_disable_roundtrip(reg, monkeypatch):
    monkeypatch.setattr(autostart, "command", lambda: '"C:\\py\\pythonw.exe" -m speakkkk')
    assert autostart.is_enabled() is False
    autostart.set_enabled(True)
    assert autostart.is_enabled() is True
    assert run_values(reg)["speakkkk"] == '"C:\\py\\pythonw.exe" -m speakkkk'
    assert autostart.registered_command() == '"C:\\py\\pythonw.exe" -m speakkkk'
    autostart.set_enabled(False)
    assert autostart.is_enabled() is False
    assert "speakkkk" not in run_values(reg)
    autostart.set_enabled(False)  # disabling twice is fine


def test_uses_hkcu_run_key(reg):
    autostart.set_enabled(True)
    assert ("CreateKeyEx", "HKCU", r"Software\Microsoft\Windows\CurrentVersion\Run") in reg.calls


def test_disable_when_run_key_missing(reg):
    autostart.set_enabled(False)
    assert autostart.is_enabled() is False


def test_enable_refreshes_stale_command(reg, monkeypatch):
    reg.keys[("HKCU", autostart.RUN_KEY)] = {"speakkkk": '"C:\\old\\python.exe" -m speakkkk', "Other": "x"}
    monkeypatch.setattr(autostart, "command", lambda: "NEW")
    autostart.set_enabled(True)
    assert run_values(reg) == {"speakkkk": "NEW", "Other": "x"}


def test_write_error_propagates(reg, monkeypatch):
    def boom(*a, **k):
        raise PermissionError("denied")
    monkeypatch.setattr(reg, "SetValueEx", boom)
    with pytest.raises(OSError):
        autostart.set_enabled(True)


def test_without_winreg(monkeypatch):
    monkeypatch.setattr(autostart, "winreg", None)
    assert autostart.is_enabled() is False
    with pytest.raises(OSError):
        autostart.set_enabled(True)


def test_command_frozen(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Program Files\speakkkk\speakkkk.exe")
    assert autostart.command() == r'"C:\Program Files\speakkkk\speakkkk.exe"'


def test_command_prefers_pythonw_and_module(tmp_path, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    pydir = tmp_path / "Python 3.14"
    pydir.mkdir()
    (pydir / "python.exe").write_bytes(b"")
    (pydir / "pythonw.exe").write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(pydir / "python.exe"))
    monkeypatch.setattr(autostart, "_is_installed", lambda: True)
    assert autostart.command() == f'"{pydir / "pythonw.exe"}" -m speakkkk'


def test_command_falls_back_to_python_without_pythonw(tmp_path, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    (tmp_path / "python.exe").write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    monkeypatch.setattr(autostart, "_is_installed", lambda: True)
    assert autostart.command() == f'"{tmp_path / "python.exe"}" -m speakkkk'


def test_command_source_checkout_uses_run_py(tmp_path, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    (tmp_path / "pythonw.exe").write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    monkeypatch.setattr(autostart, "_is_installed", lambda: False)
    checkout = tmp_path / "src dir"
    (checkout / "speakkkk").mkdir(parents=True)
    (checkout / "run.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(autostart, "_PACKAGE_DIR", checkout / "speakkkk")
    assert autostart.command() == f'"{tmp_path / "pythonw.exe"}" "{checkout / "run.py"}"'
