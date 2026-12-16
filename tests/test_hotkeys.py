"""HotkeyManager logic driven by synthetic key events and a fake keyboard backend."""

from __future__ import annotations

import pytest

from speakkkk.hotkeys import HotkeyManager, format_hotkey, parse_hotkey, validate_hotkey

CTRL, ALT, SHIFT, SPACE, F9, A, WIN, ESC, RCTRL = 29, 56, 42, 57, 67, 30, 91, 1, 157
PGDN, RIGHT = 81, 77

TABLE = {
    "ctrl": (CTRL, RCTRL), "alt": (ALT,), "shift": (SHIFT, 54), "space": (SPACE,),
    "f9": (F9,), "a": (A,), "windows": (WIN, 92), "esc": (ESC,), "enter": (28,),
    "page down": (PGDN,), "right": (RIGHT,),
}


class FakeKeyboard:
    def __init__(self) -> None:
        self.hooks: list = []
        self.hotkeys: dict[int, tuple] = {}
        self._next = 0

    def parse_hotkey(self, text: str):
        steps = []
        for step in text.split(","):
            keys = []
            for name in step.split("+"):
                name = name.strip()
                if name not in TABLE:
                    raise ValueError(f"Key {name!r} is not mapped to any known key.")
                keys.append(TABLE[name])
            steps.append(tuple(keys))
        return tuple(steps)

    def is_modifier(self, name: str) -> bool:
        return name in ("ctrl", "alt", "shift", "windows")

    def hook(self, cb):
        self.hooks.append(cb)
        return cb

    def unhook(self, cb):
        self.hooks.remove(cb)

    def add_hotkey(self, key, cb, suppress=False):
        self._next += 1
        self.hotkeys[self._next] = (key, cb, suppress)
        return self._next

    def remove_hotkey(self, handle):
        del self.hotkeys[handle]


class Recorder:
    """Plays the app: tracks calls and keeps the manager's recording flag in sync."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.mgr: HotkeyManager | None = None

    def start(self) -> None:
        self.calls.append("start")
        self.mgr.set_recording(True)

    def stop(self) -> None:
        self.calls.append("stop")
        self.mgr.set_recording(False)

    def cancel(self) -> None:
        self.calls.append("cancel")
        self.mgr.set_recording(False)


def make(hotkey="ctrl+alt+space", mode="toggle"):
    kb = FakeKeyboard()
    rec = Recorder()
    mgr = HotkeyManager(hotkey, mode, rec.start, rec.stop, rec.cancel, backend=kb, dispatch=lambda fn: fn())
    rec.mgr = mgr
    return mgr, rec, kb


def press(mgr, *codes):
    for c in codes:
        mgr.handle_event("down", c)


def release(mgr, *codes):
    for c in codes:
        mgr.handle_event("up", c)


# ── validation ───────────────────────────────────────────────────────────────


def test_parse_returns_normalized_and_combo():
    kb = FakeKeyboard()
    name, combo = parse_hotkey("  Ctrl+Alt+Space ", kb)
    assert name == "ctrl+alt+space"
    assert combo == [frozenset({CTRL, RCTRL}), frozenset({ALT}), frozenset({SPACE})]


@pytest.mark.parametrize(
    "bad, fragment",
    [
        ("", "Choose a hotkey"),
        ("ctrl+foo", "Unknown key 'foo'"),
        ("ctrl++space", "isn't a valid hotkey"),
        ("ctrl+a, a", "single key combination"),
        ("ctrl+esc", "Esc is reserved"),
        ("a", "interfere with typing"),
        ("space", "interfere with typing"),
        ("ctrl", "on its own"),
        ("ctrl+ctrl", "same key twice"),
    ],
)
def test_validation_errors_are_friendly(bad, fragment):
    with pytest.raises(ValueError) as exc:
        validate_hotkey(bad, FakeKeyboard())
    assert fragment in str(exc.value)


def test_single_function_key_and_modifier_only_combo_are_allowed():
    kb = FakeKeyboard()
    assert validate_hotkey("f9", kb) == "f9"
    assert validate_hotkey("ctrl+windows", kb) == "ctrl+windows"


def test_validation_with_real_keyboard_tables():
    assert validate_hotkey("ctrl+alt+space") == "ctrl+alt+space"
    with pytest.raises(ValueError):
        validate_hotkey("ctrl+notakey")


def test_format_hotkey():
    assert format_hotkey("ctrl+alt+space") == "Ctrl+Alt+Space"


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        make(mode="sometimes")


# ── toggle mode ──────────────────────────────────────────────────────────────


def test_toggle_press_press():
    mgr, rec, _ = make()
    press(mgr, CTRL, ALT, SPACE)
    assert rec.calls == ["start"]
    release(mgr, SPACE, ALT, CTRL)
    assert rec.calls == ["start"]
    press(mgr, CTRL, ALT, SPACE)
    assert rec.calls == ["start", "stop"]


def test_toggle_ignores_auto_repeat():
    mgr, rec, _ = make()
    press(mgr, CTRL, ALT, SPACE)
    for _ in range(10):  # Windows repeats the last key while held
        press(mgr, SPACE)
        press(mgr, ALT)
    assert rec.calls == ["start"]


def test_toggle_refires_after_releasing_only_one_key():
    mgr, rec, _ = make()
    press(mgr, CTRL, ALT, SPACE)
    release(mgr, SPACE)
    press(mgr, SPACE)
    assert rec.calls == ["start", "stop"]


def test_order_of_keys_does_not_matter_and_right_ctrl_counts():
    mgr, rec, _ = make()
    press(mgr, SPACE, ALT, RCTRL)
    assert rec.calls == ["start"]


def test_partial_combo_does_nothing():
    mgr, rec, _ = make()
    press(mgr, CTRL, SPACE)
    release(mgr, CTRL, SPACE)
    press(mgr, ALT, SPACE)
    assert rec.calls == []


def test_toggle_decision_uses_recording_flag_at_dispatch_time():
    # If the app refused to start (e.g. no mic), the next press tries to start again.
    kb = FakeKeyboard()
    calls = []
    mgr = HotkeyManager("ctrl+alt+space", "toggle", lambda: calls.append("start"),
                        lambda: calls.append("stop"), lambda: None, backend=kb, dispatch=lambda f: f())
    press(mgr, CTRL, ALT, SPACE)
    release(mgr, SPACE)
    press(mgr, SPACE)
    assert calls == ["start", "start"]


# ── hold mode ────────────────────────────────────────────────────────────────


def test_hold_starts_on_down_and_stops_on_any_release():
    mgr, rec, _ = make(mode="hold")
    press(mgr, CTRL, ALT, SPACE)
    assert rec.calls == ["start"]
    for _ in range(20):
        press(mgr, SPACE)  # auto-repeat while holding
    assert rec.calls == ["start"]
    release(mgr, ALT)  # releasing a modifier ends it too
    assert rec.calls == ["start", "stop"]
    release(mgr, SPACE, CTRL)
    assert rec.calls == ["start", "stop"]


def test_hold_release_of_unrelated_key_is_ignored():
    mgr, rec, _ = make(mode="hold")
    press(mgr, CTRL, ALT, SPACE, A)
    release(mgr, A)
    assert rec.calls == ["start"]


def test_set_mode_live():
    mgr, rec, _ = make(mode="toggle")
    mgr.set_mode("hold")
    press(mgr, CTRL, ALT, SPACE)
    release(mgr, SPACE)
    assert rec.calls == ["start", "stop"]
    assert mgr.mode == "hold"


# ── cancel ───────────────────────────────────────────────────────────────────


def test_esc_hook_only_installed_while_recording():
    mgr, rec, kb = make()
    assert kb.hotkeys == {}
    press(mgr, CTRL, ALT, SPACE)  # start → set_recording(True)
    assert len(kb.hotkeys) == 1
    (key, cb, suppress), = kb.hotkeys.values()
    assert key == "esc" and suppress is True
    cb()
    assert rec.calls == ["start", "cancel"]
    assert kb.hotkeys == {}  # Esc released back to the system


def test_esc_when_not_recording_does_nothing():
    mgr, rec, _ = make()
    mgr.handle_cancel_key()
    assert rec.calls == []


def test_esc_through_general_hook_is_not_a_cancel():
    mgr, rec, _ = make()
    press(mgr, CTRL, ALT, SPACE)
    press(mgr, ESC)
    assert rec.calls == ["start"]


def test_hold_cancel_then_release_stops_nothing_extra():
    mgr, rec, kb = make(mode="hold")
    press(mgr, CTRL, ALT, SPACE)
    next(iter(kb.hotkeys.values()))[1]()
    release(mgr, SPACE)
    # on_stop is still delivered; the app ignores it when not recording.
    assert rec.calls[:2] == ["start", "cancel"]


# ── rebinding + lifecycle ────────────────────────────────────────────────────


def test_set_hotkey_live_and_invalid_keeps_old():
    mgr, rec, _ = make()
    mgr.set_hotkey("ctrl+shift+a")
    press(mgr, CTRL, ALT, SPACE)
    assert rec.calls == []
    release(mgr, CTRL, ALT, SPACE)
    press(mgr, CTRL, SHIFT, A)
    assert rec.calls == ["start"]
    with pytest.raises(ValueError):
        mgr.set_hotkey("ctrl+nope")
    assert mgr.hotkey == "ctrl+shift+a"


def test_start_stop_hooks():
    mgr, rec, kb = make()
    mgr.start()
    mgr.start()
    assert len(kb.hooks) == 1

    class Ev:
        def __init__(self, t, c):
            self.event_type, self.scan_code = t, c

    for code in (CTRL, ALT, SPACE):
        kb.hooks[0](Ev("down", code))
    assert rec.calls == ["start"]
    mgr.stop()
    assert kb.hooks == [] and kb.hotkeys == {}


def test_default_dispatcher_runs_off_thread():
    import threading

    kb = FakeKeyboard()
    done = threading.Event()
    seen = []

    def on_start():
        seen.append(threading.current_thread().name)
        done.set()

    mgr = HotkeyManager("f9", "toggle", on_start, lambda: None, lambda: None, backend=kb)
    mgr.handle_event("down", F9)
    assert done.wait(2)
    assert seen == ["speakkkk-hotkeys"]
    mgr.stop()


# ── swallowing the completing key ───────────────────────────────────────────


def test_completing_key_is_swallowed_with_repeats_and_keyup():
    mgr, rec, _ = make("page down+right")
    assert mgr.handle_event("down", PGDN) is False      # PgDn reaches the app
    assert mgr.handle_event("down", RIGHT) is True      # → never moves the cursor
    assert rec.calls == ["start"]
    assert mgr.handle_event("down", RIGHT) is True      # auto-repeat swallowed too
    assert mgr.handle_event("up", RIGHT) is True
    assert mgr.handle_event("up", PGDN) is False
    assert rec.calls == ["start"]


def test_modifiers_are_never_swallowed():
    mgr, rec, _ = make("ctrl+alt+space")
    assert mgr.handle_event("down", CTRL) is False
    assert mgr.handle_event("down", ALT) is False
    assert mgr.handle_event("down", SPACE) is True      # no stray space typed
    assert mgr.handle_event("up", ALT) is False
    assert mgr.handle_event("up", CTRL) is False
    assert mgr.handle_event("up", SPACE) is True


def test_other_keys_pass_through():
    mgr, rec, _ = make("page down+right")
    assert mgr.handle_event("down", RIGHT) is False     # → alone is just →
    assert mgr.handle_event("up", RIGHT) is False
    assert mgr.handle_event("down", A) is False
    assert rec.calls == []


def test_hold_mode_with_two_plain_keys():
    mgr, rec, _ = make("page down+right", mode="hold")
    mgr.handle_event("down", PGDN)
    assert mgr.handle_event("down", RIGHT) is True
    for _ in range(5):
        assert mgr.handle_event("down", RIGHT) is True  # held: repeats swallowed
    assert rec.calls == ["start"]
    assert mgr.handle_event("up", RIGHT) is True
    assert rec.calls == ["start", "stop"]


def test_rebinding_clears_swallow_state():
    mgr, rec, _ = make("page down+right")
    mgr.handle_event("down", PGDN)
    mgr.handle_event("down", RIGHT)
    mgr.set_hotkey("ctrl+alt+space")
    assert mgr.handle_event("up", RIGHT) is False


def test_start_installs_a_blocking_hook():
    calls = {}

    class SuppressingKeyboard(FakeKeyboard):
        def hook(self, cb, suppress=False):
            calls["suppress"] = suppress
            return super().hook(cb)

    kb = SuppressingKeyboard()
    mgr = HotkeyManager("page down+right", "toggle", lambda: None, lambda: None, lambda: None,
                        backend=kb, dispatch=lambda fn: fn())
    mgr.start()
    assert calls["suppress"] is True
    event = type("E", (), {"event_type": "down", "scan_code": PGDN})()
    assert kb.hooks[0](event) is True                  # True = let it through


@pytest.mark.parametrize("spelling", ["pgdn+right", "PgDn + Right Arrow", "page down+→", "pagedown+arrow right"])
def test_friendly_aliases(spelling):
    assert validate_hotkey(spelling, FakeKeyboard()) == "page down+right"
