"""Windows integration: desktop shortcut, start at login, and hotkey.

    python -m murmur --install [--hotkey "page down+right"]
    python -m murmur --uninstall

The desktop shortcut starts murmur (tray + hotkey) and opens the settings
window; if murmur is already running it just opens the settings window.
Start-at-login launches the tray app quietly, without a console.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

from murmur import autostart
from murmur.config import ConfigStore

log = logging.getLogger(__name__)

SHORTCUT_NAME = "murmur.lnk"
LEGACY_SHORTCUTS = ("speakkkk.lnk",)
ASSETS = Path(__file__).resolve().parent / "assets"
ICON_PATH = ASSETS / "murmur.ico"


# ── paths ────────────────────────────────────────────────────────────────────

class _GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]


_FOLDERID_DESKTOP = _GUID(0xB4BFCC3A, 0xDB2C, 0x424C,
                          (ctypes.c_ubyte * 8)(0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41))


def desktop_dir() -> Path:
    """The user's real Desktop folder (follows OneDrive / folder redirection)."""
    try:
        shell32 = ctypes.WinDLL("shell32")
        ole32 = ctypes.WinDLL("ole32")
        shell32.SHGetKnownFolderPath.argtypes = [ctypes.POINTER(_GUID), wintypes.DWORD,
                                                 wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        out = ctypes.c_wchar_p()
        if shell32.SHGetKnownFolderPath(ctypes.byref(_FOLDERID_DESKTOP), 0, None, ctypes.byref(out)) == 0:
            try:
                return Path(out.value)
            finally:
                ole32.CoTaskMemFree(out)
    except OSError:
        pass
    return Path.home() / "Desktop"


def shortcut_path() -> Path:
    return desktop_dir() / SHORTCUT_NAME


# ── icon ─────────────────────────────────────────────────────────────────────

def ensure_icon() -> Path:
    """Write the multi-size .ico next to the package if it's missing."""
    if not ICON_PATH.exists():
        from murmur.icons import save_app_ico

        ASSETS.mkdir(parents=True, exist_ok=True)
        save_app_ico(ICON_PATH)
    return ICON_PATH


# ── shortcut ─────────────────────────────────────────────────────────────────

def _launch_target() -> tuple[str, str, str]:
    """(target exe, arguments, working dir) that open murmur without a console."""
    cmd = autostart.command()                      # '"pythonw.exe" "run.py"' or '"pythonw.exe" -m murmur'
    exe, _, rest = cmd.partition('" ')
    exe = exe.strip('"')
    args = (rest + " --settings").strip() if rest else "--settings"
    workdir = str(Path(__file__).resolve().parent.parent)
    return exe, args, workdir


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_shortcut(path: Path | None = None) -> Path:
    path = path or shortcut_path()
    exe, args, workdir = _launch_target()
    icon = ensure_icon()
    script = "; ".join([
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + _ps_quote(str(path)) + ")",
        "$s.TargetPath = " + _ps_quote(exe),
        "$s.Arguments = " + _ps_quote(args),
        "$s.WorkingDirectory = " + _ps_quote(workdir),
        "$s.IconLocation = " + _ps_quote(f"{icon},0"),
        "$s.Description = " + _ps_quote("Murmur: local voice dictation"),
        "$s.Save()",
    ])
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                   check=True, capture_output=True, text=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log.info("desktop shortcut: %s → %s %s", path, exe, args)
    return path


def remove_shortcut(path: Path | None = None) -> bool:
    path = path or shortcut_path()
    if path.exists():
        path.unlink()
        return True
    return False


def _remove_legacy_shortcuts() -> None:
    folder = shortcut_path().parent
    for name in LEGACY_SHORTCUTS:
        old = folder / name
        if old.exists():
            try:
                old.unlink()
            except OSError:
                log.warning("could not remove legacy shortcut %s", old)


# ── install / uninstall ──────────────────────────────────────────────────────

def install(hotkey: str | None = None) -> list[str]:
    """Set the hotkey (optional), enable start at login, create the desktop shortcut."""
    done: list[str] = []
    store = ConfigStore.load(apply_env=False)
    changes: dict[str, object] = {"start_with_windows": True}
    if hotkey:
        from murmur.hotkeys import validate_hotkey

        changes["hotkey"] = validate_hotkey(hotkey)
    store.update(**changes)
    if hotkey:
        from murmur.hotkeys import format_hotkey

        done.append(f"Hotkey set to {format_hotkey(store.get('hotkey'))}")
    autostart.set_enabled(True)
    done.append(f"Starts at login: {autostart.registered_command()}")
    _remove_legacy_shortcuts()
    done.append(f"Desktop shortcut: {create_shortcut()}")
    return done


def uninstall() -> list[str]:
    done: list[str] = []
    autostart.set_enabled(False)
    ConfigStore.load(apply_env=False).update(start_with_windows=False)
    done.append("Removed start at login")
    if remove_shortcut():
        done.append("Removed desktop shortcut")
    _remove_legacy_shortcuts()
    return done
