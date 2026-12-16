"""Start murmur with Windows via the per-user Run key (no admin rights needed).

``HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run``, value ``murmur``.

The command launches without a console window:

* frozen build (PyInstaller etc.): the executable itself.
* installed package: ``"...\\pythonw.exe" -m murmur``.
* source checkout that isn't installed: ``"...\\pythonw.exe" "...\\run.py"``,
  because the Run key starts processes in an arbitrary working directory
  where ``-m murmur`` couldn't find the package.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

try:
    import winreg
except ImportError:  # not Windows: the functions below raise OSError
    winreg = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

__all__ = [
    "is_enabled",
    "set_enabled",
    "migrate_legacy",
    "command",
    "RUN_KEY",
    "VALUE_NAME",
    "LEGACY_VALUE_NAMES",
]

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "murmur"
LEGACY_VALUE_NAMES = ("speakkkk",)

_PACKAGE_DIR = Path(__file__).resolve().parent


def _quote(arg: str) -> str:
    return f'"{arg}"'


def _gui_python() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        return str(exe)
    candidate = exe.with_name("pythonw.exe")
    if candidate.exists():
        return str(candidate)
    log.warning("autostart: pythonw.exe not found next to %s; a console window may appear", exe)
    return str(exe)


def _is_installed() -> bool:
    try:
        from importlib.metadata import PackageNotFoundError, distribution
        distribution("murmur")
        return True
    except PackageNotFoundError:
        return False
    except Exception:
        return False


def command() -> str:
    """The command line written to the Run key."""
    if getattr(sys, "frozen", False):
        return _quote(sys.executable)
    python = _quote(_gui_python())
    run_py = _PACKAGE_DIR.parent / "run.py"
    if not _is_installed() and run_py.is_file():
        return f"{python} {_quote(str(run_py))}"
    return f"{python} -m murmur"


def _require_winreg():
    if winreg is None:
        raise OSError("start with Windows is only available on Windows")
    return winreg


def is_enabled() -> bool:
    """True if a ``murmur`` value exists under the Run key."""
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _type = winreg.QueryValueEx(key, VALUE_NAME)
            return bool(value)
    except FileNotFoundError:
        return False
    except OSError as exc:
        log.warning("autostart: could not read Run key (%s)", exc)
        return False


def registered_command() -> str | None:
    """The command currently in the Run key, or None."""
    if winreg is None:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _type = winreg.QueryValueEx(key, VALUE_NAME)
            return str(value)
    except OSError:
        return None


def migrate_legacy() -> bool:
    """Replace any legacy Run-key entry with the current one. Never raises."""
    if winreg is None:
        return False
    try:
        found: list[str] = []
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
                for legacy in LEGACY_VALUE_NAMES:
                    try:
                        value, _type = winreg.QueryValueEx(key, legacy)
                        if value:
                            found.append(legacy)
                    except FileNotFoundError:
                        pass
        except FileNotFoundError:
            return False
        if not found:
            return False
        cmd = command()
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            for legacy in found:
                try:
                    winreg.DeleteValue(key, legacy)
                except FileNotFoundError:
                    pass
            winreg.SetValueEx(key, VALUE_NAME, 0, winreg.REG_SZ, cmd)
        log.info("autostart migrated from %s to %s: %s", ", ".join(found), VALUE_NAME, cmd)
        return True
    except Exception:
        log.exception("autostart: could not migrate legacy Run entry")
        return False


def set_enabled(enabled: bool) -> None:
    """Add (or refresh) or remove the Run entry. Raises OSError on failure."""
    reg = _require_winreg()
    try:
        if enabled:
            cmd = command()
            with reg.CreateKeyEx(reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_SET_VALUE) as key:
                reg.SetValueEx(key, VALUE_NAME, 0, reg.REG_SZ, cmd)
                for legacy in LEGACY_VALUE_NAMES:
                    try:
                        reg.DeleteValue(key, legacy)
                    except FileNotFoundError:
                        pass
            log.info("autostart enabled: %s", cmd)
        else:
            try:
                with reg.OpenKey(reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_SET_VALUE) as key:
                    for name in (VALUE_NAME, *LEGACY_VALUE_NAMES):
                        try:
                            reg.DeleteValue(key, name)
                        except FileNotFoundError:
                            pass
            except FileNotFoundError:
                pass
            log.info("autostart disabled")
    except OSError:
        log.exception("autostart: could not update Run key")
        raise
