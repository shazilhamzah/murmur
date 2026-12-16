"""Persistent configuration for murmur.

Settings live in ``%APPDATA%\\murmur\\config.json``. Environment variables
(``MURMUR_HOTKEY``, ``MURMUR_MODEL``, or legacy ``SPEAKKKK_*``) override the
file at load time for backwards compatibility, but are never written back.

Usage::

    store = ConfigStore.load()
    store.cfg.hotkey                    # read
    store.update(model="base.en")       # write + persist + notify subscribers
    store.subscribe(lambda cfg, changed: ...)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

# ── Choices (shared by tray menu + settings UI) ──────────────────────────────

MODELS: list[dict[str, str]] = [
    {"id": "tiny.en", "label": "Tiny", "size": "75 MB", "note": "Fastest"},
    {"id": "base.en", "label": "Base", "size": "145 MB", "note": "Fast, more accurate"},
    {"id": "small.en", "label": "Small", "size": "485 MB", "note": "Great accuracy"},
    {"id": "medium.en", "label": "Medium", "size": "1.5 GB", "note": "Best English accuracy"},
    {"id": "distil-large-v3", "label": "Distil Large v3", "size": "1.5 GB", "note": "Near-large quality, fast on GPU"},
    {"id": "large-v3-turbo", "label": "Large v3 Turbo", "size": "1.6 GB", "note": "Multilingual, best on GPU"},
]
MODES = ("toggle", "hold")
DEVICES = ("auto", "cpu", "cuda")
INJECT_METHODS = ("paste", "type")
OVERLAY_POSITIONS = ("bottom", "top")
THEMES = ("dark", "light", "system")


@dataclass
class Config:
    # Input
    hotkey: str = "ctrl+alt+space"
    mode: str = "toggle"                 # toggle: press/press · hold: push-to-talk
    input_device: str | None = None      # sounddevice input name; None = system default
    max_record_seconds: int = 300

    # Engine
    model: str = "tiny.en"
    device: str = "auto"                 # auto | cpu | cuda
    compute_type: str = "auto"           # auto | int8 | int8_float16 | float16 | float32
    language: str = "en"                 # ISO code, or "auto" (multilingual models only)
    cpu_threads: int = 0                 # 0 = let the engine decide

    # Text
    vocabulary: list[str] = field(default_factory=list)          # biases recognition
    replacements: dict[str, str] = field(default_factory=dict)   # "gee pee tee" -> "GPT"
    remove_fillers: bool = True          # um, uh, er …
    voice_commands: bool = True          # "new line", "period", "comma" …
    auto_capitalize: bool = True
    trailing_space: bool = True

    # Output
    inject_method: str = "paste"         # paste (clipboard + Ctrl+V) | type (SendInput)
    restore_clipboard: bool = True

    # Feedback / UI
    sounds: bool = True
    overlay: bool = True
    live_captions: bool = True           # show the text in the overlay while you speak
    overlay_position: str = "bottom"     # bottom | top
    theme: str = "dark"                  # dark | light | system

    # System
    history_size: int = 500
    start_with_windows: bool = False

    # -- helpers --------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        """Build a Config, ignoring unknown keys and falling back on bad types."""
        default = cls()
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            current = getattr(default, f.name)
            if current is None or value is None or isinstance(value, type(current)):
                kwargs[f.name] = value
            elif isinstance(current, int) and isinstance(value, (int, float)) and not isinstance(value, bool):
                kwargs[f.name] = int(value)
            else:
                log.warning("config: ignoring %s=%r (expected %s)", f.name, value, type(current).__name__)
        cfg = cls(**kwargs)
        cfg._sanitize()
        return cfg

    def _sanitize(self) -> None:
        if self.mode not in MODES:
            self.mode = "toggle"
        if self.device not in DEVICES:
            self.device = "auto"
        if self.inject_method not in INJECT_METHODS:
            self.inject_method = "paste"
        if self.overlay_position not in OVERLAY_POSITIONS:
            self.overlay_position = "bottom"
        if self.theme not in THEMES:
            self.theme = "dark"
        self.max_record_seconds = max(5, min(int(self.max_record_seconds), 3600))
        self.history_size = max(0, min(int(self.history_size), 100_000))
        self.cpu_threads = max(0, int(self.cpu_threads))
        self.hotkey = (self.hotkey or "ctrl+alt+space").strip().lower()


# ── Paths ────────────────────────────────────────────────────────────────────

def config_dir() -> Path:
    """``%APPDATA%\\murmur`` (created on demand). Override with MURMUR_HOME (or legacy SPEAKKKK_HOME)."""
    override = os.environ.get("MURMUR_HOME") or os.environ.get("SPEAKKKK_HOME")
    if override:
        base = Path(override)
        base.mkdir(parents=True, exist_ok=True)
        return base
    roaming = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    base = roaming / "murmur"
    legacy = roaming / "speakkkk"
    if not base.exists() and legacy.is_dir():
        base.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "history.jsonl"):
            src = legacy / name
            if src.is_file():
                shutil.copy2(src, base / name)
        log.info("migrated settings from %s to %s", legacy, base)
    else:
        base.mkdir(parents=True, exist_ok=True)
    return base


def config_path() -> Path:
    return config_dir() / "config.json"


def history_path() -> Path:
    return config_dir() / "history.jsonl"


def log_path() -> Path:
    return config_dir() / "murmur.log"


def cache_dir() -> Path:
    path = config_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ── Store ────────────────────────────────────────────────────────────────────

Subscriber = Callable[[Config, set[str]], None]

_ENV_OVERRIDES = {
    "SPEAKKKK_HOTKEY": "hotkey",
    "SPEAKKKK_MODEL": "model",
    "MURMUR_HOTKEY": "hotkey",
    "MURMUR_MODEL": "model",
}


class ConfigStore:
    """Thread-safe holder for the live Config with persistence and change events."""

    def __init__(self, cfg: Config, path: Path | None = None) -> None:
        self._cfg = cfg
        self._path = path
        self._lock = threading.RLock()
        self._subscribers: list[Subscriber] = []

    @classmethod
    def load(cls, path: Path | None = None, apply_env: bool = True) -> "ConfigStore":
        path = path or config_path()
        data: dict[str, Any] = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except (OSError, ValueError) as exc:
                log.error("config: could not read %s (%s); using defaults", path, exc)
                data = {}
        if apply_env:
            for env, key in _ENV_OVERRIDES.items():
                if os.environ.get(env):
                    data[key] = os.environ[env]
        store = cls(Config.from_dict(data), path)
        if not path.exists():
            store.save()
        return store

    @property
    def cfg(self) -> Config:
        """A snapshot copy – mutate via :meth:`update`, not by assignment."""
        with self._lock:
            return Config.from_dict(self._cfg.to_dict())

    def get(self, key: str) -> Any:
        with self._lock:
            return getattr(self._cfg, key)

    def update(self, **changes: Any) -> set[str]:
        """Apply changes, persist, and notify subscribers. Returns changed keys."""
        with self._lock:
            merged = self._cfg.to_dict()
            unknown = set(changes) - set(merged)
            if unknown:
                raise KeyError(f"unknown config keys: {sorted(unknown)}")
            merged.update(changes)
            new = Config.from_dict(merged)
            changed = {k for k, v in new.to_dict().items() if getattr(self._cfg, k) != v}
            if not changed:
                return changed
            self._cfg = new
            self.save()
            subscribers = list(self._subscribers)
            snapshot = Config.from_dict(new.to_dict())
        for cb in subscribers:
            try:
                cb(snapshot, changed)
            except Exception:  # a bad subscriber must not break the others
                log.exception("config subscriber failed")
        return changed

    def subscribe(self, cb: Subscriber) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(cb)

        def unsubscribe() -> None:
            with self._lock:
                if cb in self._subscribers:
                    self._subscribers.remove(cb)

        return unsubscribe

    def save(self) -> None:
        if self._path is None:
            return
        with self._lock:
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._cfg.to_dict(), indent=2), encoding="utf-8")
            os.replace(tmp, self._path)
