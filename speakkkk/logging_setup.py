"""Logging: rotating file in the config folder, plus the console when there is one."""

from __future__ import annotations

import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from speakkkk.config import log_path

FORMAT = "%(asctime)s.%(msecs)03d  %(levelname)-7s  %(name)s  %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"
_NOISY = ("PIL", "urllib3", "huggingface_hub", "filelock", "httpx", "httpcore", "faster_whisper")


def setup_logging(debug: bool = False, path: Path | None = None) -> Path | None:
    """Configure the root logger. Returns the log file path (None if it couldn't be opened)."""
    level = logging.DEBUG if debug else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    formatter = logging.Formatter(FORMAT, DATEFMT)

    file_path: Path | None = None
    try:
        file_path = path or log_path()
        fh = RotatingFileHandler(file_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8", delay=True)
        fh.setFormatter(formatter)
        root.addHandler(fh)
    except OSError as exc:
        file_path = None
        if sys.stderr is not None:
            print(f"speakkkk: could not open log file ({exc})", file=sys.stderr)

    # pythonw / the gui script has no console: sys.stderr is None there.
    if sys.stderr is not None:
        try:  # legacy code pages mangle "·", "…" and non-English transcripts
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(formatter)
        root.addHandler(ch)

    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.DEBUG if debug and name == "faster_whisper" else logging.WARNING)

    def excepthook(exc_type, exc, tb):  # type: ignore[no-untyped-def]
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logging.getLogger("speakkkk").critical("uncaught exception", exc_info=(exc_type, exc, tb))

    def thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        logging.getLogger("speakkkk").critical(
            "uncaught exception in thread %s", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook
    return file_path
