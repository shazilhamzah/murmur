"""Orchestrator tests: every dependency is a fake (no mic, model, tray or window)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from speakkkk import app as app_mod
from speakkkk.app import Deps, SpeakkkkApp
from speakkkk.config import Config, ConfigStore
from speakkkk.hotkeys import HotkeyManager

SR = 16000


# ── fakes ────────────────────────────────────────────────────────────────────


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float = 1.0) -> None:
        self.t += s


class FakeRecorder:
    def __init__(self, sample_rate=16000, device=None, on_level=None, max_seconds=300, on_max_reached=None):
        self.sample_rate, self.device, self.max_seconds_init = sample_rate, device, max_seconds
        self.on_level, self.on_max_reached = on_level, on_max_reached
        self.calls: list[str] = []
        self.samples = SR  # 1 s of audio by default
        self.fail_start: Exception | None = None
        self.stop_delay = 0.0
        self.is_recording = False

    def start(self):
        self.calls.append("start")
        if self.fail_start:
            raise self.fail_start
        self.is_recording = True

    def stop(self):
        self.calls.append("stop")
        time.sleep(self.stop_delay)
        self.is_recording = False
        return np.zeros(self.samples, dtype=np.float32)

    def cancel(self):
        self.calls.append("cancel")
        self.is_recording = False

    def set_device(self, name):
        self.calls.append(f"set_device:{name}")
        self.device = name


class FakeTranscriber:
    instances: list["FakeTranscriber"] = []

    def __init__(self, model_size="tiny.en", device="auto", compute_type="auto", language="en", cpu_threads=0):
        self.kwargs = dict(model_size=model_size, device=device, compute_type=compute_type,
                           language=language, cpu_threads=cpu_threads)
        self.model_size, self.device, self.compute_type = model_size, "cpu", "int8"
        self.language, self.cpu_threads = language, cpu_threads
        self.prompts: list = []
        self.texts = ["hello world"]
        self.fail: Exception | None = None
        self.gate: threading.Event | None = None
        self.warmed = False

    def warmup(self):
        self.warmed = True

    def transcribe(self, audio, initial_prompt=None):
        if self.gate is not None:
            assert self.gate.wait(5)
        self.prompts.append(initial_prompt)
        if self.fail:
            raise self.fail
        return self.texts.pop(0) if self.texts else "again"


class FakeInjector:
    def __init__(self, method="paste", restore_clipboard=True):
        self.method, self.restore_clipboard = method, restore_clipboard
        self.injected: list[str] = []
        self.fail: Exception | None = None

    def inject(self, text):
        if self.fail:
            raise self.fail
        self.injected.append(text)


class FakeHistory:
    def __init__(self, path, max_items=500):
        self.path, self.max_items = path, max_items
        self.entries: list[dict] = []

    def add(self, text, *, duration_s, latency_s, model):
        e = {"id": str(len(self.entries)), "text": text, "duration_s": duration_s,
             "latency_s": latency_s, "model": model}
        self.entries.insert(0, e)
        return e

    def items(self, limit=None):
        return self.entries[:limit] if limit else list(self.entries)

    def last(self):
        return self.entries[0] if self.entries else None


class FakeOverlay:
    def __init__(self, position="bottom", theme="dark"):
        self.position, self.theme = position, theme
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def method(*args):
            self.calls.append((name, *args))

        return method

    def names(self):
        return [c[0] for c in self.calls if c[0] != "set_level"]


class FakeHotkeys:
    def __init__(self, hotkey, mode, on_start, on_stop, on_cancel):
        self.hotkey, self.mode = hotkey, mode
        self.on_start, self.on_stop, self.on_cancel = on_start, on_stop, on_cancel
        self.recording_calls: list[bool] = []
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def set_recording(self, active):
        self.recording_calls.append(active)

    def set_hotkey(self, hotkey):
        if "bad" in hotkey:
            raise ValueError("Unknown key 'bad'.")
        self.hotkey = hotkey

    def set_mode(self, mode):
        self.mode = mode


class FakeSounds:
    def __init__(self):
        self.played: list[str] = []
        self.enabled: list[bool] = []

    def play(self, name):
        self.played.append(name)

    def set_enabled(self, enabled):
        self.enabled.append(enabled)


class FakePostprocess:
    @staticmethod
    def process(text, cfg):
        text = text.strip()
        return (text[:1].upper() + text[1:] + " ") if text else ""

    @staticmethod
    def build_initial_prompt(cfg):
        return ", ".join(cfg.vocabulary) or None


class FakeAutostart:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.set_calls: list[bool] = []

    def is_enabled(self):
        return self.enabled

    def set_enabled(self, value):
        self.set_calls.append(value)
        self.enabled = value


class FakeUI:
    def __init__(self, store, history, get_status, actions):
        self.store, self.history, self.get_status, self.actions = store, history, get_status, actions
        self.opened: list[str] = []
        self.closed = False

    def open(self, page="settings"):
        self.opened.append(page)

    def close(self):
        self.closed = True


class Harness:
    def __init__(self, cfg: Config | None = None, hotkeys_factory=None, model_gate: threading.Event | None = None):
        self.clock = Clock()
        self.sounds = FakeSounds()
        self.autostart = FakeAutostart()
        self.clipboard: list[str] = []
        self.transcribers: list[FakeTranscriber] = []
        self.model_gate = model_gate
        self.model_fail: Exception | None = None
        self.focus_ok = False
        self.focused: list[int] = []

        def transcriber_factory(**kw):
            if self.model_gate is not None:
                assert self.model_gate.wait(5)
            if self.model_fail:
                raise self.model_fail
            t = FakeTranscriber(**kw)
            self.transcribers.append(t)
            return t

        def focus(hwnd):
            self.focused.append(hwnd)
            return self.focus_ok

        self.deps = Deps(
            recorder_factory=FakeRecorder,
            transcriber_factory=transcriber_factory,
            injector_factory=FakeInjector,
            history_factory=FakeHistory,
            overlay_factory=FakeOverlay,
            hotkeys_factory=hotkeys_factory or FakeHotkeys,
            settings_factory=FakeUI,
            sounds=self.sounds,
            postprocess=FakePostprocess,
            autostart=self.autostart,
            list_input_devices=lambda: ["USB Mic", "Headset"],
            clipboard_copy=self.clipboard.append,
            tray_icon=None,
            foreground_window=lambda: 4242,
            focus_window=focus,
            clock=self.clock,
        )
        self.store = ConfigStore(cfg or Config())
        self.app = SpeakkkkApp(self.store, self.deps)

    # shortcuts
    @property
    def rec(self) -> FakeRecorder:
        return self.app.recorder

    @property
    def inj(self) -> FakeInjector:
        return self.app.injector

    @property
    def hist(self) -> FakeHistory:
        return self.app.history

    @property
    def ov(self) -> FakeOverlay:
        return self.app.overlay

    def dictate(self):
        assert self.app.start_dictation()
        self.clock.advance(1.5)
        assert self.app.stop_dictation()
        self.clock.advance(1.0)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEAKKKK_HOME", str(tmp_path))


@pytest.fixture
def h():
    harness = Harness()
    harness.app.start()
    assert harness.app.wait_idle()
    yield harness
    harness.app.quit()


# ── tests ────────────────────────────────────────────────────────────────────


def test_startup_loads_model_in_background(h):
    assert h.ov.calls[0] == ("start",)
    assert ("show_message", "Loading model…") in h.ov.calls
    assert h.app.state == "idle"
    assert h.app.transcriber is h.transcribers[0]
    assert h.transcribers[0].warmed
    assert h.app.hotkeys.started
    assert h.sounds.enabled == [True]
    status = h.app.get_status()
    assert status["model_loaded"] is True and status["model"] == "tiny.en" and status["device"] == "cpu"
    assert set(status) == {"state", "model", "device", "compute_type", "model_loaded", "version", "message"}


def test_toggle_flow_end_to_end(h):
    assert h.app.start_dictation()
    assert h.app.state == "recording"
    assert h.app.hotkeys.recording_calls == [True]
    assert h.sounds.played == ["start"]
    assert h.ov.names()[-1] == "show_recording"
    h.clock.advance(2)
    assert h.app.stop_dictation()
    assert h.app.hotkeys.recording_calls == [True, False]
    assert h.app.wait_idle()

    assert h.inj.injected == ["Hello world "]
    entry = h.hist.entries[0]
    assert entry["text"] == "Hello world"
    assert entry["duration_s"] == 1.0 and entry["model"] == "tiny.en"
    assert entry["latency_s"] >= 0
    assert ("show_done", "Hello world") in h.ov.calls
    assert h.sounds.played == ["start", "stop", "done"]
    assert h.app.state == "idle"


def test_initial_prompt_comes_from_postprocess():
    harness = Harness(Config(vocabulary=["Kubernetes", "speakkkk"]))
    harness.app.start()
    harness.app.wait_idle()
    harness.dictate()
    harness.app.wait_idle()
    assert harness.transcribers[0].prompts == ["Kubernetes, speakkkk"]
    harness.app.quit()


def test_hotkey_callbacks_drive_the_app(h):
    hk = h.app.hotkeys
    hk.on_start()
    assert h.app.state == "recording"
    h.clock.advance(1)
    hk.on_stop()
    h.app.wait_idle()
    assert h.inj.injected == ["Hello world "]


def test_double_stop_race_transcribes_once(h):
    h.app.start_dictation()
    h.rec.stop_delay = 0.05  # widen the race window
    barrier = threading.Barrier(4)
    results = []

    def stopper():
        barrier.wait()
        results.append(h.app.stop_dictation())

    threads = [threading.Thread(target=stopper) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    h.app.wait_idle()
    assert sorted(results) == [False, False, False, True]
    assert h.rec.calls.count("stop") == 1
    assert len(h.transcribers[0].prompts) == 1
    assert len(h.inj.injected) == 1


def test_state_is_transcribing_immediately_after_stop(h):
    gate = threading.Event()
    h.transcribers[0].gate = gate
    h.app.start_dictation()
    h.clock.advance(1)
    h.app.stop_dictation()
    assert h.app.state == "transcribing"  # before the worker has even started
    assert h.app.stop_dictation() is False  # a second "stop" is a no-op
    gate.set()
    h.app.wait_idle()
    assert h.app.state == "idle"


def test_quick_restart_is_debounced(h):
    h.app.start_dictation()
    h.clock.advance(1)
    h.app.stop_dictation()
    h.clock.advance(0.1)
    assert h.app.start_dictation() is False  # bounce / accidental double tap
    h.clock.advance(0.5)
    assert h.app.start_dictation() is True
    h.app.cancel_dictation()


def test_press_while_transcribing_starts_new_recording_and_keeps_order(h):
    """Design: presses during transcription are not ignored; a new utterance is recorded
    and queued. Results are injected in order, and the 'done' feedback is held back while
    the user is recording so it doesn't clobber the recording pill."""
    gate = threading.Event()
    t = h.transcribers[0]
    t.gate = gate
    t.texts = ["first", "second"]
    h.app.start_dictation()
    h.clock.advance(1)
    h.app.stop_dictation()
    h.clock.advance(1)
    assert h.app.start_dictation() is True
    assert h.app.state == "recording"
    gate.set()
    h.app.wait_idle()
    assert h.inj.injected == ["First "]
    assert ("show_done", "First") not in h.ov.calls  # still recording
    assert h.app.state == "recording"
    h.clock.advance(1)
    h.app.stop_dictation()
    h.app.wait_idle()
    assert h.inj.injected == ["First ", "Second "]
    assert ("show_done", "Second") in h.ov.calls
    assert h.app.state == "idle"


def test_cancel_discards_audio(h):
    h.app.start_dictation()
    assert h.app.cancel_dictation() is True
    h.app.wait_idle()
    assert "cancel" in h.rec.calls and "stop" not in h.rec.calls
    assert h.inj.injected == [] and h.hist.entries == []
    assert h.sounds.played[-1] == "cancel"
    assert h.app.hotkeys.recording_calls == [True, False]
    assert h.app.state == "idle"
    assert h.app.cancel_dictation() is False


def test_too_short_recording_is_discarded(h):
    h.app.start_dictation()
    h.rec.samples = int(SR * 0.1)
    h.app.stop_dictation()
    h.app.wait_idle()
    assert h.inj.injected == []
    assert h.transcribers[0].prompts == []
    assert h.app.state == "idle"


def test_no_speech_shows_message_and_skips_history(h):
    h.transcribers[0].texts = ["   "]
    h.dictate()
    h.app.wait_idle()
    assert h.inj.injected == [] and h.hist.entries == []
    assert ("show_message", "No speech detected") in h.ov.calls
    assert h.app.state == "idle"


def test_recording_before_model_ready_waits_then_transcribes():
    gate = threading.Event()
    harness = Harness(model_gate=gate)
    harness.app.start()
    assert harness.app.state == "loading"
    assert harness.app.start_dictation()  # record anyway
    assert harness.app.state == "recording"
    harness.clock.advance(1)
    harness.app.stop_dictation()
    assert harness.app.state == "transcribing"
    assert ("show_transcribing",) in harness.ov.calls
    time.sleep(0.05)
    assert harness.inj.injected == []
    gate.set()
    assert harness.app.wait_idle()
    assert harness.inj.injected == ["Hello world "]
    assert harness.app.state == "idle"
    harness.app.quit()


def test_transcription_error_goes_to_error_then_idle(h):
    h.transcribers[0].fail = RuntimeError("boom")
    h.dictate()
    h.app.wait_idle()
    assert any(c[0] == "show_error" and "boom" in c[1] for c in h.ov.calls)
    assert h.sounds.played[-1] == "error"
    assert h.app.state == "error"
    assert "boom" in h.app.get_status()["message"]
    h.clock.advance(app_mod.ERROR_FLASH_SECONDS + 1)
    assert h.app.state == "idle"
    # and it recovers
    h.transcribers[0].fail = None
    h.dictate()
    h.app.wait_idle()
    assert h.inj.injected == ["Hello world "]


def test_mic_error_on_start(h):
    h.rec.fail_start = RuntimeError("No microphone found")
    assert h.app.start_dictation() is False
    assert h.app.state == "error"
    assert ("show_error", "No microphone found") in h.ov.calls
    assert h.app.hotkeys.recording_calls == []


def test_injection_failure_copies_to_clipboard_and_keeps_history(h):
    h.inj.fail = OSError("SendInput failed")
    h.dictate()
    h.app.wait_idle()
    assert h.clipboard == ["Hello world"]
    assert h.hist.entries[0]["text"] == "Hello world"
    assert any(c[0] == "show_error" and "clipboard" in c[1] for c in h.ov.calls)


def test_model_load_failure_is_an_error_state():
    harness = Harness()
    harness.model_fail = RuntimeError("no such model")
    harness.app.start()
    harness.app.wait_idle()
    assert harness.app.state == "error"
    assert "no such model" in harness.app.get_status()["message"]
    harness.dictate()
    harness.app.wait_idle()
    assert harness.inj.injected == []
    # fixing the config reloads and recovers
    harness.model_fail = None
    harness.store.update(model="base.en")
    harness.app.wait_idle()
    assert harness.app.state in ("idle", "error")  # error flash may still be visible
    harness.clock.advance(10)
    assert harness.app.state == "idle"
    assert harness.app.transcriber.model_size == "base.en"
    harness.app.quit()


def test_failed_reload_keeps_previous_model(h):
    old = h.app.transcriber
    h.model_fail = RuntimeError("CUDA out of memory")
    h.store.update(model="large-v3-turbo")
    h.app.wait_idle()
    assert h.app.transcriber is old
    assert any(c[0] == "show_error" and "Still using tiny.en" in c[1] for c in h.ov.calls)
    h.clock.advance(10)
    assert h.app.state == "idle"


def test_max_length_auto_stops(h):
    h.app.start_dictation()
    h.rec.on_max_reached()
    deadline = time.time() + 2
    # The stop runs on its own thread: wait for the result, not just for recording
    # to end (wait_idle() could otherwise queue ahead of the transcription job).
    while not h.inj.injected and time.time() < deadline:
        time.sleep(0.01)
    assert h.inj.injected == ["Hello world "]


def test_level_goes_to_overlay_only_while_recording(h):
    h.rec.on_level(0.5)
    assert ("set_level", 0.5) not in h.ov.calls
    h.app.start_dictation()
    h.rec.on_level(0.7)
    assert ("set_level", 0.7) in h.ov.calls
    h.app.cancel_dictation()


# ── live config ──────────────────────────────────────────────────────────────


def test_config_live_apply(h):
    s = h.store
    s.update(hotkey="ctrl+shift+d", mode="hold")
    assert h.app.hotkeys.hotkey == "ctrl+shift+d" and h.app.hotkeys.mode == "hold"

    s.update(input_device="USB Mic")
    assert "set_device:USB Mic" in h.rec.calls

    s.update(inject_method="type", restore_clipboard=False)
    assert h.inj.method == "type" and h.inj.restore_clipboard is False

    s.update(sounds=False)
    assert h.sounds.enabled[-1] is False

    s.update(overlay_position="top", theme="light")
    assert ("set_position", "top") in h.ov.calls and ("set_theme", "light") in h.ov.calls

    s.update(history_size=42)
    assert h.hist.max_items == 42

    s.update(start_with_windows=True)
    assert h.autostart.set_calls == [True]

    s.update(overlay=False)
    assert h.ov.calls[-1] == ("hide",)
    n = len(h.ov.calls)
    h.dictate()
    h.app.wait_idle()
    assert len(h.ov.calls) == n  # overlay disabled: no calls besides set_level
    assert h.inj.injected == ["Hello world "]


@pytest.mark.parametrize("key, value", [("model", "base.en"), ("device", "cpu"), ("compute_type", "int8"),
                                        ("language", "auto"), ("cpu_threads", 4)])
def test_engine_changes_reload_transcriber(h, key, value):
    h.store.update(**{key: value})
    assert h.app.state == "loading"
    h.app.wait_idle()
    assert len(h.transcribers) == 2
    new = h.transcribers[-1]
    assert h.app.transcriber is new
    assert new.kwargs["model_size" if key == "model" else key] == value
    assert h.app.state == "idle"


def test_rapid_model_changes_only_load_the_last(h):
    gate = threading.Event()
    h.transcribers[0].gate = gate
    h.dictate()  # occupy the worker
    for m in ("base.en", "small.en", "medium.en"):
        h.store.update(model=m)
    gate.set()
    h.app.wait_idle()
    assert [t.model_size for t in h.transcribers] == ["tiny.en", "medium.en"]


def test_invalid_hotkey_reverts_config(h):
    h.store.update(hotkey="ctrl+bad")
    assert h.store.get("hotkey") == "ctrl+alt+space"
    assert h.app.hotkeys.hotkey == "ctrl+alt+space"
    assert any(c[0] == "show_error" for c in h.ov.calls)


def test_max_record_seconds_rebuilds_recorder_on_next_start(h):
    old = h.rec
    h.store.update(max_record_seconds=60)
    assert h.app.recorder is old
    h.app.start_dictation()
    assert h.app.recorder is not old and h.app.recorder.max_seconds_init == 60
    h.app.cancel_dictation()


def test_autostart_registry_wins_at_startup():
    harness = Harness()
    harness.autostart.enabled = True
    harness.app.start()
    assert harness.store.get("start_with_windows") is True
    assert harness.autostart.set_calls == [True]  # refreshed the Run-key command once
    harness.app.quit()


# ── actions, settings, tray, quit ────────────────────────────────────────────


def test_settings_ui_and_actions(h):
    h.app.open_settings("history")
    ui = h.app.ui
    assert isinstance(ui, FakeUI) and ui.opened == ["history"]
    assert ui.get_status()["state"] == "idle"
    assert set(ui.actions) == {"toggle", "reload_model", "copy_text", "paste_text",
                               "open_config_folder", "list_input_devices", "test_sound"}
    assert ui.actions["list_input_devices"]() == ["USB Mic", "Headset"]
    ui.actions["copy_text"]("hi")
    assert h.clipboard == ["hi"]
    ui.actions["test_sound"]()
    assert h.sounds.played[-1] == "done"
    ui.actions["toggle"]()
    assert h.app.state == "recording"
    h.clock.advance(1)
    ui.actions["toggle"]()
    h.app.wait_idle()
    assert h.inj.injected == ["Hello world "]
    ui.actions["reload_model"]()
    h.app.wait_idle()
    assert len(h.transcribers) == 2
    h.app.open_settings()
    assert ui.opened == ["history", "settings"]


def test_paste_text_targets_last_window_or_copies(h):
    assert h.app.paste_text("abc") == "copied"  # no dictation target yet
    assert h.clipboard == ["abc"]
    h.dictate()
    h.app.wait_idle()
    h.focus_ok = True
    assert h.app.paste_text("xyz") == "pasted"
    assert h.focused[-1] == 4242
    deadline = time.time() + 2
    while "xyz" not in h.inj.injected and time.time() < deadline:
        time.sleep(0.01)
    assert "xyz" in h.inj.injected


def test_copy_last(h):
    assert h.app.copy_last() is False
    h.dictate()
    h.app.wait_idle()
    assert h.app.copy_last() is True
    assert h.clipboard == ["Hello world"]


def test_tray_menu_builds(h):
    h.dictate()
    h.app.wait_idle()
    menu = h.app._build_menu()
    items = list(menu.items)
    texts = [i.text for i in items if i.text]
    assert texts[0] == "Ready · Ctrl+Alt+Space"
    assert "Start dictation" in texts and "Quit" in texts
    toggle = next(i for i in items if i.text == "Start dictation")
    assert toggle.default
    recent = next(i for i in items if i.text == "Recent")
    assert [s.text for s in recent.submenu.items] == ["Hello world"]
    model = next(i for i in items if i.text == "Model")
    checked = [s.text for s in model.submenu.items if s.checked]
    assert len(checked) == 1 and checked[0].startswith("Tiny")
    mic = next(i for i in items if i.text == "Microphone")
    assert [s.text for s in mic.submenu.items] == ["System default", "USB Mic", "Headset"]
    mode = next(i for i in items if i.text == "Mode")
    push = next(s for s in mode.submenu.items if s.text == "Push-to-talk")
    push(None)  # pystray calls actions with the icon
    assert h.store.get("mode") == "hold"
    assert h.app._tooltip() == "speakkkk — Ready · tiny.en (cpu)"


def test_quit_shuts_everything_down():
    harness = Harness()
    harness.app.start()
    harness.app.wait_idle()
    harness.app.open_settings()
    harness.app.start_dictation()

    class Icon:
        stopped = False

        def stop(self):
            self.stopped = True

    harness.app.icon = icon = Icon()
    harness.app.quit()
    assert harness.app.hotkeys.stopped
    assert "cancel" in harness.rec.calls
    assert ("stop",) in harness.ov.calls
    assert harness.app.ui.closed
    assert icon.stopped
    assert not harness.app._worker.is_alive()
    assert harness.app.start_dictation() is False
    harness.app.quit()  # idempotent


def test_real_hotkey_manager_end_to_end():
    """Real HotkeyManager + fake keyboard backend wired into the app."""
    from tests.test_hotkeys import ALT, CTRL, SPACE, FakeKeyboard

    kb = FakeKeyboard()

    def factory(hotkey, mode, on_start, on_stop, on_cancel):
        return HotkeyManager(hotkey, mode, on_start, on_stop, on_cancel, backend=kb, dispatch=lambda f: f())

    harness = Harness(hotkeys_factory=factory)
    harness.app.start()
    harness.app.wait_idle()
    mgr = harness.app.hotkeys
    for c in (CTRL, ALT, SPACE):
        mgr.handle_event("down", c)
    for _ in range(5):
        mgr.handle_event("down", SPACE)  # auto-repeat
    assert harness.app.state == "recording"
    mgr.handle_event("up", SPACE)
    harness.clock.advance(1)
    mgr.handle_event("down", SPACE)
    harness.app.wait_idle()
    assert harness.inj.injected == ["Hello world "]

    # Esc cancels only while recording
    harness.clock.advance(1)
    mgr.handle_event("up", SPACE)
    mgr.handle_event("down", SPACE)
    assert harness.app.state == "recording"
    esc_cb = next(iter(kb.hotkeys.values()))[1]
    esc_cb()
    assert harness.app.state == "idle" and kb.hotkeys == {}

    # live switch to push-to-talk
    harness.store.update(mode="hold")
    harness.clock.advance(1)
    mgr.handle_event("up", SPACE)
    mgr.handle_event("down", SPACE)
    assert harness.app.state == "recording"
    harness.clock.advance(1)
    mgr.handle_event("up", CTRL)
    harness.app.wait_idle()
    assert harness.inj.injected == ["Hello world ", "Again "]
    harness.app.quit()


# ── live captions ────────────────────────────────────────────────────────────


class LiveRecorder(FakeRecorder):
    def snapshot(self, since=0.0):
        return np.ones(SR, dtype=np.float32) * 0.1, 0.0


def _live_harness(**cfg_changes):
    harness = Harness(Config(**cfg_changes))
    harness.deps.recorder_factory = LiveRecorder
    harness.app.recorder = harness.app._make_recorder(harness.store.cfg)
    FakeTranscriber.transcribe_live = lambda self, audio, prompt=None, timestamps=False: [(0.0, 1.0, "live words")]
    harness.app.start()
    assert harness.app.wait_idle()
    return harness


def _wait(cond, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline and not cond():
        time.sleep(0.01)
    return cond()


def test_live_captions_reach_overlay_and_stop_with_recording():
    h = _live_harness()
    try:
        assert h.app.start_dictation()
        assert _wait(lambda: ("set_caption", "Live words") in h.ov.calls)
        h.clock.advance(1.5)
        assert h.app.stop_dictation()
        assert h.app._live is None
        n = sum(1 for c in h.ov.calls if c[0] == "set_caption")
        time.sleep(0.1)
        assert sum(1 for c in h.ov.calls if c[0] == "set_caption") == n
        assert h.app.wait_idle()
        assert h.inj.injected == ["Hello world "]  # the paste still comes from the full pass
    finally:
        h.app.quit()
        del FakeTranscriber.transcribe_live


def test_live_captions_can_be_turned_off():
    h = _live_harness(live_captions=False)
    try:
        assert h.app.start_dictation()
        time.sleep(0.15)
        assert h.app._live is None
        assert not any(c[0] == "set_caption" for c in h.ov.calls)
        h.app.cancel_dictation()
    finally:
        h.app.quit()
        del FakeTranscriber.transcribe_live
