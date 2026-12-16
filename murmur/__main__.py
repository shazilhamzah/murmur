"""Entry point: ``python -m murmur``, ``python run.py``, or the ``murmur`` / ``murmurw`` scripts."""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Model downloads: no symlink nag on Windows, no "unauthenticated requests" banner.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from murmur import __version__  # noqa: E402

APP_USER_MODEL_ID = "murmur.app"

log = logging.getLogger("murmur")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="murmur",
        description="Local, private voice dictation for Windows. Runs in the system tray.",
    )
    parser.add_argument("--debug", action="store_true", help="verbose logging (also written to the log file)")
    parser.add_argument("--settings", action="store_true", help="open the settings window on start")
    parser.add_argument("--install", action="store_true",
                        help="start at login + desktop shortcut (combine with --hotkey to set the hotkey)")
    parser.add_argument("--uninstall", action="store_true", help="remove start at login and the desktop shortcut")
    parser.add_argument("--hotkey", metavar="KEYS", help='set the hotkey, e.g. "page down+right" or "ctrl+alt+space"')
    parser.add_argument("--version", action="version", version=f"murmur {__version__}")
    parser.add_argument("--smoke-test", metavar="PATH", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _say(message: str) -> None:
    """Print if there's a console; otherwise show a message box (pythonw)."""
    if sys.stderr is not None:
        print(message, file=sys.stderr)
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "murmur", 0x40)
    except Exception:
        pass


def set_dpi_awareness() -> None:
    """Per-monitor v2 DPI awareness, best effort, before any window exists."""
    import ctypes
    from ctypes import wintypes

    try:
        user32 = ctypes.WinDLL("user32")
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = [wintypes.HANDLE]
        fn.restype = wintypes.BOOL
        if fn(wintypes.HANDLE(-4)):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return
    except (AttributeError, OSError):
        pass
    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        if shcore.SetProcessDpiAwareness(2) == 0:  # PROCESS_PER_MONITOR_DPI_AWARE
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.WinDLL("user32").SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def set_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> None:
    """Group taskbar entries / toasts under one identity, best effort."""
    import ctypes
    from ctypes import wintypes

    try:
        shell32 = ctypes.WinDLL("shell32")
        fn = shell32.SetCurrentProcessExplicitAppUserModelID
        fn.argtypes = [wintypes.LPCWSTR]
        fn.restype = ctypes.c_long
        fn(app_id)
    except (AttributeError, OSError):
        pass


def _setup_command(args: argparse.Namespace) -> int:
    """--install / --uninstall / --hotkey: change settings, then exit."""
    from murmur import install

    try:
        if args.uninstall:
            lines = install.uninstall()
        elif args.install:
            lines = install.install(hotkey=args.hotkey)
        else:
            from murmur.config import ConfigStore
            from murmur.hotkeys import format_hotkey, validate_hotkey

            store = ConfigStore.load(apply_env=False)
            store.update(hotkey=validate_hotkey(args.hotkey))
            lines = [f"Hotkey set to {format_hotkey(store.get('hotkey'))}"]
    except (ValueError, OSError, RuntimeError) as exc:
        _say(f"murmur: {exc}")
        return 1
    _say("\n".join(lines) + "\n(Restart murmur if it's running so it picks up the change.)")
    return 0


def _smoke_test(out_path: str) -> int:
    """Verify frozen/runtime imports and bundled assets without starting the app."""
    from pathlib import Path

    dest = Path(out_path)
    try:
        import ctranslate2  # noqa: F401
        import faster_whisper
        import keyboard  # noqa: F401
        import murmur
        import murmur.app  # noqa: F401
        import murmur.overlay  # noqa: F401
        import murmur.ui.server  # noqa: F401
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        import pystray  # noqa: F401
        import sounddevice  # noqa: F401

        pkg_root = Path(murmur.__file__).parent
        fw_root = Path(faster_whisper.__file__).parent
        required = [
            pkg_root / "ui" / "web" / "index.html",
            pkg_root / "ui" / "web" / "app.js",
            pkg_root / "assets" / "murmur.ico",
            fw_root / "assets" / "silero_vad_v6.onnx",
        ]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"missing asset: {path}")

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(f"ok murmur {__version__}\n", encoding="utf-8")
        return 0
    except Exception as exc:
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(f"fail: {exc}\n", encoding="utf-8")
        except Exception:
            pass
        return 1


def main(argv: list[str] | None = None) -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")

    args = _parse_args(argv)
    if args.smoke_test:
        return _smoke_test(args.smoke_test)

    if sys.platform != "win32":
        _say("murmur only supports Windows.")
        return 1

    set_dpi_awareness()
    set_app_user_model_id()

    from murmur.logging_setup import setup_logging
    from murmur.single_instance import SingleInstance, show_already_running_message

    log_file = setup_logging(debug=args.debug)

    if args.install or args.uninstall or args.hotkey:
        return _setup_command(args)

    instance = SingleInstance()
    if not instance.acquire():
        log.info("already running; asking the running instance to open settings")
        if not instance.signal_running():
            show_already_running_message()
        return 0

    try:
        from murmur.app import MurmurApp
        from murmur.config import ConfigStore

        log.info("murmur %s · Python %s · log %s", __version__, sys.version.split()[0], log_file)
        store = ConfigStore.load()
        app = MurmurApp(store, open_settings_on_start=args.settings)
        instance.listen(lambda: app.open_settings("settings"))
        app.run()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        log.critical("murmur failed to start", exc_info=True)
        _say(f"murmur failed to start: {exc}\n\nDetails are in {log_file}.")
        return 1
    finally:
        instance.release()


if __name__ == "__main__":
    sys.exit(main())
