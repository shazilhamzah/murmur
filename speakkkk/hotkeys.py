"""Global hotkeys: toggle and push-to-talk, plus Esc to cancel.

The ``keyboard`` library feeds raw key events into :meth:`HotkeyManager.handle_event`.
All the combo/auto-repeat logic lives there and is pure, so tests drive it with
synthetic ``(event_type, scan_code)`` pairs and a fake backend.

Behaviour:

* ``toggle`` mode: the combo fires once when it becomes fully pressed. It must be
  released (any of its keys) before it can fire again, so key auto-repeat never
  re-triggers it. Each firing calls ``on_stop`` if a dictation is recording,
  otherwise ``on_start``.
* ``hold`` mode (push-to-talk): ``on_start`` when the combo becomes fully pressed,
  ``on_stop`` as soon as any combo key is released. Auto-repeat is ignored.
* Esc cancels, but only while recording: a suppressing Esc hook is installed by
  :meth:`set_recording(True)` and removed by ``set_recording(False)``, so Esc is
  never swallowed otherwise.
* The key that completes the combo (e.g. Space in ctrl+alt+space, Right in
  page down+right) is swallowed, along with its auto-repeats and key-up, so the
  hotkey never types a character or moves the cursor in the focused app. Keys
  pressed earlier in the combo, and modifiers, are never swallowed.
* Matching is "all combo keys down" (extra keys held at the same time don't block
  it), which stays robust if Windows ever drops a key-up event.

Callbacks run on a dedicated dispatcher thread, never on the keyboard hook thread,
so slow work (opening the microphone) can't stall the system-wide hook.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable

log = logging.getLogger(__name__)

MODES = ("toggle", "hold")
CANCEL_KEY = "esc"

_MODIFIERS = {
    "ctrl", "left ctrl", "right ctrl", "control",
    "alt", "left alt", "right alt", "alt gr",
    "shift", "left shift", "right shift",
    "windows", "left windows", "right windows", "win", "command",
}
# Friendly spellings → names the keyboard library knows.
_ALIASES = {
    "pgdn": "page down", "pagedown": "page down", "pgup": "page up", "pageup": "page up",
    "del": "delete", "ins": "insert", "esc": "esc", "escape": "esc",
    "arrow right": "right", "right arrow": "right", "arrow left": "left", "left arrow": "left",
    "arrow up": "up", "up arrow": "up", "arrow down": "down", "down arrow": "down",
    "→": "right", "←": "left", "↑": "up", "↓": "down", "win": "windows",
}
# Keys that would wreck normal typing if used on their own.
_BARE_KEY_BLOCKLIST = {"space", "enter", "return", "tab", "backspace", "delete", "caps lock"}

Callback = Callable[[], Any]


def _keyboard_backend() -> Any:
    import keyboard  # imported lazily so tests never touch the real hook

    return keyboard


def _is_modifier(name: str, backend: Any) -> bool:
    if name in _MODIFIERS:
        return True
    checker = getattr(backend, "is_modifier", None)
    if checker is None:
        return False
    try:
        return bool(checker(name))
    except Exception:
        return False


def parse_hotkey(hotkey: str, backend: Any | None = None) -> tuple[str, list[frozenset[int]]]:
    """Validate ``hotkey`` and return ``(normalized, combo)``.

    ``combo`` is one set of acceptable scan codes per key (e.g. left or right Ctrl).
    Raises :class:`ValueError` with a message fit to show to the user.
    """
    text = (hotkey or "").strip().lower()
    if not text:
        raise ValueError("Choose a hotkey, for example ctrl+alt+space.")
    if "," in text:
        raise ValueError("Use a single key combination (no sequences), for example ctrl+alt+space.")
    parts = [_ALIASES.get(p.strip(), p.strip()) for p in text.split("+")]
    text = "+".join(parts)
    if any(not p for p in parts):
        raise ValueError(f"'{hotkey}' isn't a valid hotkey. Join keys with '+', for example ctrl+alt+space.")
    if len(set(parts)) != len(parts):
        raise ValueError(f"'{hotkey}' lists the same key twice.")
    if any(p in ("esc", "escape") for p in parts):
        raise ValueError("Esc is reserved for cancelling a dictation. Choose another key.")

    kb = backend or _keyboard_backend()
    for part in parts:
        try:
            kb.parse_hotkey(part)
        except Exception:
            raise ValueError(
                f"Unknown key '{part}'. Use names like ctrl, alt, shift, windows, space, f9 or a letter."
            ) from None
    try:
        steps = kb.parse_hotkey(text)
    except Exception:
        raise ValueError(f"'{hotkey}' isn't a valid hotkey. Try something like ctrl+alt+space.") from None
    if len(steps) != 1:
        raise ValueError("Use a single key combination (no sequences), for example ctrl+alt+space.")

    if len(parts) == 1:
        only = parts[0]
        if _is_modifier(only, kb):
            raise ValueError(f"'{only}' on its own would fire on every shortcut. Add another key, e.g. {only}+space.")
        if len(only) == 1 or only in _BARE_KEY_BLOCKLIST:
            raise ValueError(f"'{only}' on its own would interfere with typing. Add a modifier, e.g. ctrl+alt+{only}.")

    combo = [frozenset(int(code) for code in key) for key in steps[0]]
    if not combo or any(not key for key in combo):
        raise ValueError(f"'{hotkey}' isn't a valid hotkey. Try something like ctrl+alt+space.")
    return "+".join(parts), combo


def validate_hotkey(hotkey: str, backend: Any | None = None) -> str:
    """Return the normalized hotkey string, or raise ValueError with a friendly message."""
    return parse_hotkey(hotkey, backend)[0]


_DISPLAY = {
    "page down": "PgDn", "page up": "PgUp", "right": "→", "left": "←", "up": "↑", "down": "↓",
    "windows": "Win", "esc": "Esc", "caps lock": "Caps Lock", "print screen": "PrtSc",
}


def format_hotkey(hotkey: str) -> str:
    """``ctrl+alt+space`` → ``Ctrl+Alt+Space``, ``page down+right`` → ``PgDn+→`` for display."""
    parts = [p.strip() for p in (hotkey or "").split("+") if p.strip()]
    return "+".join(_DISPLAY.get(p, p.upper() if len(p) == 1 else p.title()) for p in parts)


class _Dispatcher:
    """Runs callbacks one at a time on a daemon thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue[Callback | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def __call__(self, fn: Callback) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="speakkkk-hotkeys", daemon=True)
                self._thread.start()
        self._queue.put(fn)

    def _run(self) -> None:
        while True:
            fn = self._queue.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:
                log.exception("hotkey callback failed")

    def stop(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._queue.put(None)
            self._thread = None


class HotkeyManager:
    def __init__(
        self,
        hotkey: str,
        mode: str,
        on_start: Callback,
        on_stop: Callback,
        on_cancel: Callback,
        *,
        backend: Any | None = None,
        dispatch: Callable[[Callback], None] | None = None,
    ) -> None:
        self._kb = backend
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_cancel = on_cancel
        self._own_dispatcher = _Dispatcher() if dispatch is None else None
        self._dispatch = dispatch or self._own_dispatcher

        self._lock = threading.RLock()      # guards key state
        self._hook_lock = threading.Lock()  # guards backend (un)registration
        self._hotkey, self._combo = parse_hotkey(hotkey, self._backend)
        self._modifier_codes = self._modifiers_of(self._hotkey, self._combo)
        self._mode = self._check_mode(mode)
        self._pressed: set[int] = set()
        self._swallowed: set[int] = set()   # keys whose down we blocked; block their repeats + up
        self._combo_down = False
        self._recording = False
        self._hook: Any = None
        self._esc_handle: Any = None
        self._started = False

    # -- properties --------------------------------------------------------

    @property
    def _backend(self) -> Any:
        if self._kb is None:
            self._kb = _keyboard_backend()
        return self._kb

    @property
    def hotkey(self) -> str:
        return self._hotkey

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def recording(self) -> bool:
        return self._recording

    def _modifiers_of(self, hotkey: str, combo: list[frozenset[int]]) -> frozenset[int]:
        codes: set[int] = set()
        for name, key in zip(hotkey.split("+"), combo):
            if _is_modifier(name, self._backend):
                codes |= key
        return frozenset(codes)

    @staticmethod
    def _check_mode(mode: str) -> str:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Use 'toggle' or 'hold' (push-to-talk).")
        return mode

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Install the global keyboard hook (idempotent)."""
        with self._hook_lock:
            if self._started:
                return
            try:
                self._hook = self._backend.hook(self._on_raw_event, suppress=True)
            except TypeError:  # backends without suppression (tests)
                self._hook = self._backend.hook(self._on_raw_event)
            self._started = True
        log.info("hotkey %s registered (%s mode)", self._hotkey, self._mode)

    def stop(self) -> None:
        """Remove every hook this manager installed and stop the dispatcher."""
        with self._hook_lock:
            if self._hook is not None:
                try:
                    self._backend.unhook(self._hook)
                except Exception:
                    log.debug("unhook failed", exc_info=True)
                self._hook = None
            self._remove_esc_locked()
            self._started = False
        if self._own_dispatcher is not None:
            self._own_dispatcher.stop()

    # -- live changes ------------------------------------------------------

    def set_hotkey(self, hotkey: str) -> None:
        """Rebind. Raises ValueError (friendly message) and keeps the old binding if invalid."""
        normalized, combo = parse_hotkey(hotkey, self._backend)
        modifiers = self._modifiers_of(normalized, combo)
        with self._lock:
            self._hotkey, self._combo = normalized, combo
            self._modifier_codes = modifiers
            self._swallowed.clear()
            self._pressed.clear()
            self._combo_down = False
        log.info("hotkey rebound to %s", normalized)

    def set_mode(self, mode: str) -> None:
        mode = self._check_mode(mode)
        with self._lock:
            self._mode = mode
            self._combo_down = False
        log.info("hotkey mode set to %s", mode)

    def set_recording(self, active: bool) -> None:
        """Tell the manager whether a dictation is recording (drives toggle + Esc)."""
        self._recording = bool(active)
        with self._hook_lock:
            if active and self._esc_handle is None:
                try:
                    self._esc_handle = self._backend.add_hotkey(
                        CANCEL_KEY, self.handle_cancel_key, suppress=True
                    )
                except Exception:
                    log.warning("could not register Esc-to-cancel", exc_info=True)
            elif not active:
                self._remove_esc_locked()

    def _remove_esc_locked(self) -> None:
        if self._esc_handle is not None:
            try:
                self._backend.remove_hotkey(self._esc_handle)
            except Exception:
                log.debug("remove Esc hotkey failed", exc_info=True)
            self._esc_handle = None

    # -- event handling (pure, testable) ------------------------------------

    def _on_raw_event(self, event: Any) -> bool:
        """Blocking-hook callback: True lets the key through, False swallows it."""
        try:
            return not self.handle_event(getattr(event, "event_type", ""), getattr(event, "scan_code", None))
        except Exception:
            log.exception("hotkey event handling failed")
            return True

    def _is_combo_key(self, scan_code: int) -> bool:
        return any(scan_code in key for key in self._combo)

    def handle_event(self, event_type: str, scan_code: int | None) -> bool:
        """Feed one key event (``"down"``/``"up"``, scan code). Returns True to swallow it."""
        if scan_code is None:
            return False
        action: str | None = None
        swallow = False
        with self._lock:
            if event_type == "down":
                repeat = scan_code in self._pressed
                self._pressed.add(scan_code)
                if scan_code in self._swallowed:
                    return True  # auto-repeat of the key that fired the combo
                if repeat or self._combo_down:
                    return False  # auto-repeat, or the combo already fired
                if all(self._pressed & key for key in self._combo):
                    self._combo_down = True
                    action = "press"
                    if scan_code not in self._modifier_codes:
                        self._swallowed.add(scan_code)
                        swallow = True
            elif event_type == "up":
                self._pressed.discard(scan_code)
                if scan_code in self._swallowed:
                    self._swallowed.discard(scan_code)
                    swallow = True
                if self._combo_down and self._is_combo_key(scan_code):
                    self._combo_down = False
                    if self._mode == "hold":
                        action = "release"
            mode = self._mode

        if action == "press":
            if mode == "hold":
                self._dispatch(self._on_start)
            else:
                self._dispatch(self._toggle)
        elif action == "release":
            self._dispatch(self._on_stop)
        return swallow

    def _toggle(self) -> None:
        # Decided on the dispatcher thread, after earlier callbacks have updated
        # the recording flag, so two fast presses become start → stop.
        if self._recording:
            self._on_stop()
        else:
            self._on_start()

    def handle_cancel_key(self, *_args: Any) -> None:
        """Esc pressed (runs on the hook thread when suppressing, so stay quick)."""
        if self._recording:
            self._dispatch(self._on_cancel)
