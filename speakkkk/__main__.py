"""Entry point: ``python -m speakkkk``, ``python run.py``, or the ``speakkkk`` / ``speakkkkw`` scripts."""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Model downloads: no symlink nag on Windows, no "unauthenticated requests" banner.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from speakkkk import __version__  # noqa: E402

APP_USER_MODEL_ID = "speakkkk.app"

log = logging.getLogger("speakkkk")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="speakkkk",
        description="Local, private voice dictation for Windows. Runs in the system tray.",
    )
    parser.add_argument("--debug", action="store_true", help="verbose logging (also written to the log file)")
    parser.add_argument("--settings", action="store_true", help="open the settings window on start")
    parser.add_argument("--install", action="store_true",
                        help="start at login + desktop shortcut (combine with --hotkey to set the hotkey)")
    parser.add_argument("--uninstall", action="store_true", help="remove start at login and the desktop shortcut")
    parser.add_argument("--hotkey", metavar="KEYS", help='set the hotkey, e.g. "page down+right" or "ctrl+alt+space"')
    parser.add_argument("--version", action="version", version=f"speakkkk {__version__}")
    return parser.parse_args(argv)


def _say(message: str) -> None:
    """Print if there's a console; otherwise show a message box (pythonw)."""
    if sys.stderr is not None:
        print(message, file=sys.stderr)
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "speakkkk", 0x40)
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
    from speakkkk import install

    try:
        if args.uninstall:
            lines = install.uninstall()
        elif args.install:
            lines = install.install(hotkey=args.hotkey)
        else:
            from speakkkk.config import ConfigStore
            from speakkkk.hotkeys import format_hotkey, validate_hotkey

            store = ConfigStore.load(apply_env=False)
            store.update(hotkey=validate_hotkey(args.hotkey))
            lines = [f"Hotkey set to {format_hotkey(store.get('hotkey'))}"]
    except (ValueError, OSError, RuntimeError) as exc:
        _say(f"speakkkk: {exc}")
        return 1
    _say("\n".join(lines) + "\n(Restart speakkkk if it's running so it picks up the change.)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if sys.platform != "win32":
        _say("speakkkk only supports Windows.")
        return 1

    set_dpi_awareness()
    set_app_user_model_id()

    from speakkkk.logging_setup import setup_logging
    from speakkkk.single_instance import SingleInstance, show_already_running_message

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
        from speakkkk.app import SpeakkkkApp
        from speakkkk.config import ConfigStore

        log.info("speakkkk %s · Python %s · log %s", __version__, sys.version.split()[0], log_file)
        store = ConfigStore.load()
        app = SpeakkkkApp(store, open_settings_on_start=args.settings)
        instance.listen(lambda: app.open_settings("settings"))
        app.run()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        log.critical("speakkkk failed to start", exc_info=True)
        _say(f"speakkkk failed to start: {exc}\n\nDetails are in {log_file}.")
        return 1
    finally:
        instance.release()


if __name__ == "__main__":
    sys.exit(main())
