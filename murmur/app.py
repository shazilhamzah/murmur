"""murmur orchestrator: state machine, hotkeys, tray, live config, pipeline.

State
-----
Two pieces of state, both guarded by ``self._lock``:

* the **pipeline**: ``_recording`` (mic open) and ``_pending`` (utterances
  stopped but not yet injected), and
* the **model**: ``loading`` → ``ready`` (or ``error``).

The public state shown in the tray / overlay / settings UI is derived::

    recording     if the mic is open
    transcribing  elif utterances are pending
    loading       elif the model is (re)loading
    error         elif the model failed to load, or an error happened < 4 s ago
    idle          otherwise

so the lifecycle reads ``loading → idle ⇄ recording → transcribing → idle``.

Design decisions
----------------
* Stopping is atomic: ``_recording`` flips to False and ``_pending`` increments
  under the lock *before* any work is handed off, so a second press can never
  stop (or transcribe) the same recording twice.
* Pressing the hotkey while a previous utterance is still transcribing **starts a
  new recording** (it is not ignored). Utterances are transcribed and injected
  strictly in order by a single worker thread.
* A start within 250 ms of a stop is ignored (switch bounce / accidental double tap).
* The same worker thread loads the model, so recording before the model is ready
  just queues the utterance; it is transcribed as soon as the model is loaded
  (the overlay shows "transcribing" meanwhile). No timeout.
* Every side effect goes through injectable dependencies (:class:`Deps`) so tests
  run without audio, a model, a tray or a window.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from murmur import __version__
from murmur.config import MODELS, Config, ConfigStore, config_dir, history_path
from murmur.hotkeys import format_hotkey

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_AUDIO_SECONDS = 0.3
DEBOUNCE_SECONDS = 0.25
ERROR_FLASH_SECONDS = 4.0
RECENT_IN_MENU = 5
MODEL_KEYS = frozenset({"model", "device", "compute_type", "language", "cpu_threads"})

STATE_LABELS = {
    "idle": "Ready",
    "recording": "Recording",
    "transcribing": "Transcribing",
    "loading": "Loading model",
    "error": "Error",
}


# ── Dependencies ─────────────────────────────────────────────────────────────


class _NullOverlay:
    """Used when the overlay module can't be imported: every call is a no-op."""

    def __getattr__(self, _name: str) -> Callable[..., None]:
        return lambda *a, **k: None


class _NullSounds:
    @staticmethod
    def play(_name: str) -> None:
        return None

    @staticmethod
    def set_enabled(_enabled: bool) -> None:
        return None


class _NullAutostart:
    @staticmethod
    def is_enabled() -> bool:
        return False

    @staticmethod
    def set_enabled(_enabled: bool) -> None:
        raise RuntimeError("start-with-Windows support is unavailable")


@dataclass
class Deps:
    """Factories and modules the app talks to. Tests pass fakes."""

    recorder_factory: Callable[..., Any]       # AudioRecorder(sample_rate, device, on_level, max_seconds, on_max_reached)
    transcriber_factory: Callable[..., Any]    # Transcriber(model_size, device, compute_type, language, cpu_threads)
    injector_factory: Callable[..., Any]       # TextInjector(method, restore_clipboard)
    history_factory: Callable[..., Any]        # History(path, max_items)
    overlay_factory: Callable[..., Any]        # Overlay(position, theme)
    hotkeys_factory: Callable[..., Any]        # HotkeyManager(hotkey, mode, on_start, on_stop, on_cancel)
    settings_factory: Callable[..., Any] | None  # SettingsUI(store, history, get_status, actions)
    sounds: Any                                # module: play(name), set_enabled(bool)
    postprocess: Any                           # module: process(text, cfg), build_initial_prompt(cfg)
    autostart: Any                             # module: is_enabled(), set_enabled(bool)
    list_input_devices: Callable[[], list[str]]
    clipboard_copy: Callable[[str], None]
    tray_icon: Callable[[str, str], Any] | None = None   # icons.tray_icon(state, theme)
    foreground_window: Callable[[], int] | None = None
    focus_window: Callable[[int], bool] | None = None
    clock: Callable[[], float] = time.monotonic


def default_deps() -> Deps:
    """Wire the real modules. Optional UI pieces degrade to no-ops if broken."""
    from murmur import postprocess
    from murmur.hotkeys import HotkeyManager
    from murmur.injector import TextInjector
    from murmur.history import History
    from murmur.recorder import AudioRecorder
    from murmur.transcriber import Transcriber

    try:
        from murmur.overlay import Overlay as overlay_factory
    except Exception:
        log.exception("overlay unavailable; continuing without it")
        overlay_factory = lambda **_kw: _NullOverlay()  # noqa: E731
    try:
        from murmur import sounds
    except Exception:
        log.exception("sounds unavailable; continuing silently")
        sounds = _NullSounds()
    try:
        from murmur import autostart
    except Exception:
        log.exception("autostart unavailable")
        autostart = _NullAutostart()
    try:
        from murmur.icons import tray_icon
    except Exception:
        log.exception("icons unavailable; using a plain tray icon")
        tray_icon = _fallback_tray_icon
    try:
        from murmur.ui import SettingsUI as settings_factory
    except Exception:
        log.exception("settings window unavailable")
        settings_factory = None

    return Deps(
        recorder_factory=AudioRecorder,
        transcriber_factory=Transcriber,
        injector_factory=TextInjector,
        history_factory=History,
        overlay_factory=overlay_factory,
        hotkeys_factory=HotkeyManager,
        settings_factory=settings_factory,
        sounds=sounds,
        postprocess=postprocess,
        autostart=autostart,
        list_input_devices=AudioRecorder.list_input_devices,
        clipboard_copy=win_clipboard_copy,
        tray_icon=tray_icon,
        foreground_window=win_foreground_window,
        focus_window=win_focus_window,
    )


# ── Small Win32 helpers (ctypes, correct handle types) ───────────────────────


def win_clipboard_copy(text: str) -> None:
    """Put ``text`` on the clipboard as CF_UNICODETEXT."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalFree.restype = wintypes.HGLOBAL

    data = text.encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
    if not handle:
        raise OSError("GlobalAlloc failed")
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        kernel32.GlobalFree(handle)
        raise OSError("GlobalLock failed")
    ctypes.memmove(ptr, data, len(data))
    kernel32.GlobalUnlock(handle)

    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.02)
    else:
        kernel32.GlobalFree(handle)
        raise OSError("the clipboard is busy")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT; system owns it now
            kernel32.GlobalFree(handle)
            raise OSError("SetClipboardData failed")
    finally:
        user32.CloseClipboard()


def win_foreground_window() -> int:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.GetForegroundWindow.restype = wintypes.HWND
    return int(user32.GetForegroundWindow() or 0)


def win_focus_window(hwnd: int) -> bool:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    if not hwnd or not user32.IsWindow(hwnd):
        return False
    return bool(user32.SetForegroundWindow(hwnd))


def _system_uses_light_theme() -> bool:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
        ) as key:
            return bool(winreg.QueryValueEx(key, "SystemUsesLightTheme")[0])
    except OSError:
        return False


def _fallback_tray_icon(state: str, theme: str = "dark") -> Any:
    from PIL import Image, ImageDraw

    colors = {"idle": "#8AB4F8", "recording": "#F28B82", "transcribing": "#FDD663",
              "loading": "#9AA0A6", "error": "#F28B82"}
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([8, 8, 56, 56], fill=colors.get(state, "#9AA0A6"))
    return img


def _truncate(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ── App ──────────────────────────────────────────────────────────────────────


class MurmurApp:
    def __init__(self, store: ConfigStore, deps: Deps | None = None, *, open_settings_on_start: bool = False) -> None:
        self.store = store
        self.deps = deps or default_deps()
        self._clock = self.deps.clock
        self._open_settings_on_start = open_settings_on_start

        self._lock = threading.RLock()
        self._recording = False
        self._pending = 0
        self._record_started = 0.0
        self._last_stop = float("-inf")
        self._model_state = "loading"
        self._model_message: str | None = None
        self._error_message: str | None = None
        self._error_until = 0.0
        self._load_gen = 0
        self._closing = False
        self._recorder_stale = False
        self._last_target: int = 0
        self._devices_cache: tuple[float, list[str]] | None = None
        self._live: Any = None  # LiveCaptioner while recording with live captions on

        self._jobs: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._unsubscribe: Callable[[], None] | None = None

        cfg = store.cfg
        self.transcriber: Any = None
        self.recorder = self._make_recorder(cfg)
        self.injector = self.deps.injector_factory(method=cfg.inject_method, restore_clipboard=cfg.restore_clipboard)
        self.history = self.deps.history_factory(history_path(), max_items=cfg.history_size)
        self.overlay = self.deps.overlay_factory(position=cfg.overlay_position, theme=cfg.theme)
        self.hotkeys = self.deps.hotkeys_factory(
            cfg.hotkey, cfg.mode, self._on_hotkey_start, self._on_hotkey_stop, self._on_hotkey_cancel
        )
        self.ui: Any = None
        self.icon: Any = None

    def _make_recorder(self, cfg: Config) -> Any:
        return self.deps.recorder_factory(
            sample_rate=SAMPLE_RATE,
            device=cfg.input_device,
            on_level=self._on_level,
            max_seconds=cfg.max_record_seconds,
            on_max_reached=self._on_max_reached,
        )

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start everything except the tray loop (tests call this directly)."""
        migrate = getattr(self.deps.autostart, "migrate_legacy", None)
        if callable(migrate):
            self._safe("autostart.migrate_legacy", migrate)
        self._sync_autostart(self.store.cfg)  # before subscribing: no redundant registry write
        cfg = self.store.cfg
        self._unsubscribe = self.store.subscribe(self._on_config_changed)
        self._safe("sounds.set_enabled", self.deps.sounds.set_enabled, cfg.sounds)
        self._safe("overlay.start", self.overlay.start)
        self._worker = threading.Thread(target=self._worker_loop, name="murmur-worker", daemon=True)
        self._worker.start()
        try:
            self.hotkeys.start()
        except Exception as exc:
            log.exception("hotkey registration failed")
            self._fail(f"Couldn't register the hotkey {cfg.hotkey}: {exc}")
        self.request_model_reload(initial=True)
        log.info("murmur %s started · hotkey %s (%s mode)", __version__, cfg.hotkey, cfg.mode)
        if self._open_settings_on_start:
            self.open_settings("settings")

    def run(self) -> None:
        """Start the app and block in the tray loop until Quit."""
        import pystray

        self.start()
        self.icon = pystray.Icon("murmur", self._tray_image(), self._tooltip(), menu=self._build_menu())
        self.icon.run(setup=self._tray_setup)

    def _tray_setup(self, icon: Any) -> None:
        icon.visible = True
        self._refresh_tray(rebuild_menu=False)

    def quit(self) -> None:
        with self._lock:
            if self._closing:
                return
            self._closing = True
            was_recording = self._recording
            self._recording = False
        log.info("quitting")
        self._stop_live()
        if self._unsubscribe:
            self._unsubscribe()
        self._safe("hotkeys.stop", self.hotkeys.stop)
        if was_recording:
            self._safe("recorder.cancel", self.recorder.cancel)
        close = getattr(self.recorder, "close", None)
        if callable(close):
            self._safe("recorder.close", close)
        self._jobs.put(None)
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=2.0)
        self._safe("overlay.stop", self.overlay.stop)
        if self.ui is not None:
            self._safe("ui.close", self.ui.close)
        if self.icon is not None:
            self._safe("icon.stop", self.icon.stop)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until queued jobs are done (for tests and scripted use)."""
        done = threading.Event()
        self._jobs.put(done.set)
        return done.wait(timeout)

    # ── state ────────────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        with self._lock:
            if self._recording:
                return "recording"
            if self._pending:
                return "transcribing"
            if self._model_state == "loading":
                return "loading"
            if self._model_state == "error" or self._clock() < self._error_until:
                return "error"
            return "idle"

    @property
    def is_recording(self) -> bool:
        return self._recording

    def get_status(self) -> dict[str, Any]:
        cfg = self.store.cfg
        t = self.transcriber
        state = self.state
        with self._lock:
            if self._model_message:
                message = self._model_message
            elif self._clock() < self._error_until:
                message = self._error_message
            elif state == "loading":
                message = f"Loading {cfg.model}…"
            else:
                message = None
        return {
            "state": state,
            "model": getattr(t, "model_size", cfg.model) if t else cfg.model,
            "device": getattr(t, "device", cfg.device) if t else cfg.device,
            "compute_type": getattr(t, "compute_type", cfg.compute_type) if t else cfg.compute_type,
            "model_loaded": t is not None,
            "version": __version__,
            "message": message,
        }

    # ── dictation control ────────────────────────────────────────────────

    def _on_hotkey_start(self) -> None:
        self.start_dictation()

    def _on_hotkey_stop(self) -> None:
        self.stop_dictation()

    def _on_hotkey_cancel(self) -> None:
        self.cancel_dictation()

    def toggle(self) -> None:
        if self._recording:
            self.stop_dictation()
        else:
            self.start_dictation()

    def start_dictation(self) -> bool:
        with self._lock:
            if self._closing or self._recording:
                return False
            now = self._clock()
            if now - self._last_stop < DEBOUNCE_SECONDS:
                log.debug("start ignored (debounce)")
                return False
            if self._recorder_stale:
                self.recorder = self._make_recorder(self.store.cfg)
                self._recorder_stale = False
            try:
                self.recorder.start()
            except Exception as exc:
                log.warning("could not start recording: %s", exc)
                error: Exception | None = exc
            else:
                error = None
                self._recording = True
                self._record_started = now
                self._safe("hotkeys.set_recording", self.hotkeys.set_recording, True)
        if error is not None:
            self._fail(str(error) or "Couldn't open the microphone")
            return False
        log.info("recording started")
        self._sound("start")
        self._ov("show_recording", self._hotkey_hint())
        self._start_live()
        self._refresh_tray()
        return True

    def stop_dictation(self) -> bool:
        with self._lock:
            if not self._recording:
                return False
            # Atomic transition: nobody else can stop this recording now.
            self._recording = False
            self._pending += 1
            now = self._clock()
            self._last_stop = now
            self._safe("hotkeys.set_recording", self.hotkeys.set_recording, False)
            try:
                audio = self.recorder.stop()
            except Exception as exc:
                self._pending -= 1
                audio, error = None, exc
            else:
                error = None
        self._stop_live()
        if error is not None:
            log.exception("recorder.stop failed", exc_info=error)
            self._fail(f"Recording failed: {error}")
            return False

        if self.deps.foreground_window is not None:
            try:
                self._last_target = int(self.deps.foreground_window() or 0)
            except Exception:
                self._last_target = 0

        duration = (len(audio) if audio is not None else 0) / SAMPLE_RATE
        if duration < MIN_AUDIO_SECONDS:
            with self._lock:
                self._pending -= 1
            log.info("recording too short (%.2fs); discarded", duration)
            self._sound("cancel")
            self._ov("show_message", "Too short, nothing to transcribe")
            self._refresh_tray()
            return True

        log.info("recording stopped (%.1fs audio)", duration)
        self._sound("stop")
        self._ov("show_transcribing")
        self._refresh_tray()
        self._jobs.put(lambda: self._transcribe_job(audio, now, duration))
        return True

    def cancel_dictation(self) -> bool:
        with self._lock:
            if not self._recording:
                return False
            self._recording = False
            self._last_stop = self._clock()
            self._safe("hotkeys.set_recording", self.hotkeys.set_recording, False)
            self._safe("recorder.cancel", self.recorder.cancel)
        self._stop_live()
        log.info("recording cancelled")
        self._sound("cancel")
        self._ov("show_message", "Cancelled")
        self._refresh_tray()
        return True

    # ── live captions ────────────────────────────────────────────────────

    def _start_live(self) -> None:
        """Begin re-transcribing the recording continuously for the overlay caption."""
        cfg = self.store.cfg
        if not (cfg.live_captions and cfg.overlay):
            return
        if not callable(getattr(self.recorder, "snapshot", None)) or not callable(
            getattr(self.overlay, "set_caption", None)
        ):
            return
        from murmur.config import Config
        from murmur.live import LiveCaptioner

        pp = self.deps.postprocess
        live_cfg = Config.from_dict({**cfg.to_dict(), "trailing_space": False})

        def get_transcriber() -> Any:
            t = self.transcriber
            return t if callable(getattr(t, "transcribe_live", None)) else None

        live = LiveCaptioner(
            get_transcriber,
            self.recorder.snapshot,
            self._on_caption,
            base_prompt=self._safe("build_initial_prompt", pp.build_initial_prompt, cfg),
            process=lambda text: pp.process(text, live_cfg),
        )
        self._live = live
        live.start()

    def _stop_live(self) -> None:
        live, self._live = self._live, None
        if live is not None:
            live.stop()
            if live.pass_times:
                avg = sum(live.pass_times) / len(live.pass_times)
                log.info("live captions: %d updates, %.0f ms per update", len(live.pass_times), avg * 1000)

    def _on_caption(self, text: str) -> None:
        if self._recording:
            self._ov("set_caption", text)

    def _on_level(self, level: float) -> None:
        # Audio thread: must stay cheap and lock-free.
        if self._recording:
            try:
                self.overlay.set_level(level)
            except Exception:
                pass

    def _on_max_reached(self) -> None:
        log.info("max recording length reached; stopping")
        threading.Thread(target=self.stop_dictation, name="murmur-autostop", daemon=True).start()

    # ── worker ───────────────────────────────────────────────────────────

    def _worker_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception:
                log.exception("worker job failed")

    def _transcribe_job(self, audio: Any, t_stop: float, duration: float) -> None:
        finished = False

        def finish() -> None:
            nonlocal finished
            if not finished:
                finished = True
                with self._lock:
                    self._pending -= 1

        try:
            transcriber = self.transcriber
            if transcriber is None:
                raise RuntimeError(self._model_message or "the speech model isn't loaded")
            cfg = self.store.cfg
            prompt = self.deps.postprocess.build_initial_prompt(cfg)
            t0 = self._clock()
            raw = transcriber.transcribe(audio, initial_prompt=prompt)
            asr_s = self._clock() - t0
            text = self.deps.postprocess.process(raw or "", cfg)
            clean = text.strip()
            if not clean:
                finish()
                log.info("no speech detected (%.1fs audio, asr %.2fs)", duration, asr_s)
                if not self._recording:
                    self._ov("show_message", "No speech detected")
                return

            inject_error: Exception | None = None
            try:
                self.injector.inject(text)
            except Exception as exc:
                inject_error = exc
            latency = self._clock() - t_stop
            model = getattr(transcriber, "model_size", cfg.model)
            try:
                self.history.add(clean, duration_s=round(duration, 2), latency_s=round(latency, 3), model=model)
            except Exception:
                log.exception("could not save history")
            finish()
            log.info(
                "dictated %d words · audio %.1fs · asr %.2fs · latency %.2fs · %s",
                len(clean.split()), duration, asr_s, latency, model,
            )
            log.debug("text: %r", clean)

            if inject_error is not None:
                log.error("injection failed: %s", inject_error)
                if type(inject_error).__name__ == "InjectionError" and str(inject_error):
                    # The injector's message is user-facing (e.g. elevated window) and
                    # paste mode already left the transcript on the clipboard.
                    self._fail(str(inject_error))
                else:
                    copied = self._copy_quietly(clean)
                    self._fail(
                        "Couldn't type into the active window."
                        + (" Text copied to clipboard." if copied else "")
                    )
            elif not self._recording:
                self._ov("show_done", clean)
                self._sound("done")
        except Exception as exc:
            finish()
            log.exception("transcription failed")
            self._fail(f"Transcription failed: {exc}")
        finally:
            finish()
            self._refresh_tray(rebuild_menu=True)

    def request_model_reload(self, initial: bool = False) -> None:
        """(Re)load the transcriber on the worker thread; newer requests supersede older ones."""
        with self._lock:
            self._load_gen += 1
            gen = self._load_gen
            self._model_state = "loading"
            self._model_message = None
        model = self.store.get("model")
        if not self._recording:
            self._ov("show_message", "Loading model…" if initial else f"Loading {model}…")
        self._refresh_tray()
        self._jobs.put(lambda: self._load_model_job(gen))

    def _load_model_job(self, gen: int) -> None:
        with self._lock:
            if gen != self._load_gen:
                return  # superseded by a newer request
        cfg = self.store.cfg
        t0 = self._clock()
        log.info("loading model %s (device=%s, compute=%s)", cfg.model, cfg.device, cfg.compute_type)
        try:
            transcriber = self.deps.transcriber_factory(
                model_size=cfg.model,
                device=cfg.device,
                compute_type=cfg.compute_type,
                language=cfg.language,
                cpu_threads=cfg.cpu_threads,
            )
        except Exception as exc:
            log.exception("model load failed")
            with self._lock:
                current = gen == self._load_gen
                has_old = self.transcriber is not None
                if current:
                    self._model_state = "ready" if has_old else "error"
                    self._model_message = None if has_old else f"Couldn't load {cfg.model}: {exc}"
            if current:
                old = getattr(self.transcriber, "model_size", "") if has_old else ""
                self._fail(f"Couldn't load {cfg.model}: {exc}" + (f" Still using {old}." if old else ""))
            self._refresh_tray()
            return

        try:
            transcriber.warmup()
        except Exception:
            log.warning("model warmup failed", exc_info=True)

        with self._lock:
            self.transcriber = transcriber
            if gen == self._load_gen:
                self._model_state = "ready"
                self._model_message = None
            busy = self._recording or self._pending > 0
        log.info(
            "model %s ready on %s (%s) in %.1fs",
            getattr(transcriber, "model_size", cfg.model),
            getattr(transcriber, "device", cfg.device),
            getattr(transcriber, "compute_type", cfg.compute_type),
            self._clock() - t0,
        )
        if not busy and gen == self._load_gen:
            self._ov("show_message", f"Ready · {format_hotkey(cfg.hotkey)}")
        self._refresh_tray()

    # ── config live-apply ────────────────────────────────────────────────

    def _on_config_changed(self, cfg: Config, changed: set[str]) -> None:
        log.info("config changed: %s", ", ".join(sorted(changed)))
        if "hotkey" in changed:
            try:
                self.hotkeys.set_hotkey(cfg.hotkey)
            except ValueError as exc:
                old = self.hotkeys.hotkey
                self._fail(str(exc))
                if old and old != cfg.hotkey:
                    self.store.update(hotkey=old)  # keep config honest: revert to the working binding
        if "mode" in changed:
            self._safe("hotkeys.set_mode", self.hotkeys.set_mode, cfg.mode)
        if changed & MODEL_KEYS:
            self.request_model_reload()
        if "input_device" in changed:
            self._safe("recorder.set_device", self.recorder.set_device, cfg.input_device)
        if "max_record_seconds" in changed:
            if hasattr(self.recorder, "max_seconds"):
                self._safe("recorder.max_seconds", setattr, self.recorder, "max_seconds", cfg.max_record_seconds)
            else:
                with self._lock:
                    self._recorder_stale = True  # rebuilt on the next start
        if "inject_method" in changed:
            self.injector.method = cfg.inject_method
        if "restore_clipboard" in changed:
            self.injector.restore_clipboard = cfg.restore_clipboard
        if "sounds" in changed:
            self._safe("sounds.set_enabled", self.deps.sounds.set_enabled, cfg.sounds)
        if "overlay" in changed and not cfg.overlay:
            self._safe("overlay.hide", self.overlay.hide)
        if "overlay_position" in changed:
            self._safe("overlay.set_position", self.overlay.set_position, cfg.overlay_position)
        if "theme" in changed:
            self._safe("overlay.set_theme", self.overlay.set_theme, cfg.theme)
        if "history_size" in changed:
            self.history.max_items = cfg.history_size
        if "start_with_windows" in changed:
            try:
                self.deps.autostart.set_enabled(cfg.start_with_windows)
            except Exception as exc:
                log.exception("autostart change failed")
                self._fail(f"Couldn't change start with Windows: {exc}")
        self._refresh_tray(rebuild_menu=True)

    def _sync_autostart(self, cfg: Config) -> None:
        """At startup the registry is the source of truth (the user may have changed it elsewhere)."""
        try:
            enabled = bool(self.deps.autostart.is_enabled())
        except Exception:
            log.warning("could not read autostart state", exc_info=True)
            return
        if enabled:
            # Refresh the Run-key command in case the install moved.
            self._safe("autostart.set_enabled", self.deps.autostart.set_enabled, True)
        if enabled != cfg.start_with_windows:
            self.store.update(start_with_windows=enabled)

    # ── actions (tray + settings UI) ─────────────────────────────────────

    def actions(self) -> dict[str, Callable[..., Any]]:
        return {
            "toggle": self.toggle,
            "reload_model": self.request_model_reload,
            "copy_text": self.copy_text,
            "paste_text": self.paste_text,
            "open_config_folder": self.open_config_folder,
            "list_input_devices": lambda: self.input_devices(refresh=True),
            "test_sound": lambda: self._sound("done"),
        }

    def copy_text(self, text: str) -> bool:
        ok = self._copy_quietly(text)
        if ok:
            self._ov("show_message", "Copied to clipboard")
        else:
            self._fail("Couldn't copy to the clipboard")
        return ok

    def paste_text(self, text: str) -> str:
        """Paste into the window that last received a dictation; fall back to the clipboard.

        Returns ``"pasted"`` or ``"copied"`` (or ``"failed"``).
        """
        target = self._last_target
        focused = False
        if target and self.deps.focus_window is not None:
            try:
                focused = bool(self.deps.focus_window(target))
            except Exception:
                focused = False
        if focused:
            def _do() -> None:
                time.sleep(0.08)  # let the focus change settle
                try:
                    self.injector.inject(text)
                except Exception as exc:
                    log.error("paste failed: %s", exc)
                    self.copy_text(text)

            threading.Thread(target=_do, name="murmur-paste", daemon=True).start()
            return "pasted"
        return "copied" if self.copy_text(text) else "failed"

    def copy_last(self) -> bool:
        last = self._history_last()
        if not last:
            self._ov("show_message", "Nothing dictated yet")
            return False
        return self.copy_text(last.get("text", ""))

    def open_config_folder(self) -> None:
        os.startfile(str(config_dir()))  # type: ignore[attr-defined]

    def open_settings(self, page: str = "settings") -> None:
        try:
            if self.ui is None:
                if self.deps.settings_factory is None:
                    raise RuntimeError("the settings window failed to load (see the log)")
                self.ui = self.deps.settings_factory(self.store, self.history, self.get_status, self.actions())
            self.ui.open(page)
        except Exception as exc:
            log.exception("could not open settings")
            self._fail(f"Couldn't open settings: {exc}")

    def input_devices(self, refresh: bool = False) -> list[str]:
        now = self._clock()
        if not refresh and self._devices_cache and now - self._devices_cache[0] < 30:
            return list(self._devices_cache[1])
        try:
            devices = list(self.deps.list_input_devices())
        except Exception:
            log.warning("could not list input devices", exc_info=True)
            devices = self._devices_cache[1] if self._devices_cache else []
        self._devices_cache = (now, devices)
        return list(devices)

    # ── feedback helpers ─────────────────────────────────────────────────

    def _fail(self, message: str) -> None:
        """Surface an error everywhere: log, overlay (or tray balloon), sound, tray icon."""
        log.error(message)
        with self._lock:
            self._error_message = message
            self._error_until = self._clock() + ERROR_FLASH_SECONDS
        if self.store.get("overlay"):
            self._ov("show_error", message)
        elif self.icon is not None:
            self._safe("icon.notify", self.icon.notify, _truncate(message, 250), "Murmur")
        self._sound("error")
        self._refresh_tray()
        timer = threading.Timer(ERROR_FLASH_SECONDS + 0.1, self._refresh_tray)
        timer.daemon = True
        timer.start()

    def _ov(self, method: str, *args: Any) -> None:
        if not self.store.get("overlay"):
            return
        self._safe(f"overlay.{method}", getattr(self.overlay, method), *args)

    def _sound(self, name: str) -> None:
        self._safe("sounds.play", self.deps.sounds.play, name)

    def _copy_quietly(self, text: str) -> bool:
        try:
            self.deps.clipboard_copy(text)
            return True
        except Exception:
            log.exception("clipboard copy failed")
            return False

    def _hotkey_hint(self) -> str:
        cfg = self.store.cfg
        if cfg.mode == "hold":
            return "Release to finish · Esc to cancel"
        return f"{format_hotkey(cfg.hotkey)} to finish · Esc to cancel"

    @staticmethod
    def _safe(what: str, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception:
            log.exception("%s failed", what)
            return None

    def _history_items(self, limit: int) -> list[dict]:
        try:
            return list(self.history.items(limit))
        except Exception:
            log.exception("could not read history")
            return []

    def _history_last(self) -> dict | None:
        try:
            return self.history.last()
        except Exception:
            log.exception("could not read history")
            return None

    # ── tray ─────────────────────────────────────────────────────────────

    def _tray_theme(self) -> str:
        theme = self.store.get("theme")
        if theme == "system":
            return "light" if _system_uses_light_theme() else "dark"
        return theme

    def _tray_image(self) -> Any:
        factory = self.deps.tray_icon or _fallback_tray_icon
        try:
            return factory(self.state, self._tray_theme())
        except Exception:
            log.exception("tray icon render failed")
            return _fallback_tray_icon(self.state)

    def _tooltip(self) -> str:
        status = self.get_status()
        label = STATE_LABELS.get(status["state"], status["state"])
        return _truncate(f"murmur — {label} · {status['model']} ({status['device']})", 127)

    def _status_line(self) -> str:
        state = self.state
        label = STATE_LABELS.get(state, state)
        if state == "idle":
            return f"Ready · {format_hotkey(self.store.get('hotkey'))}"
        if state == "error":
            msg = self.get_status()["message"]
            return _truncate(f"Error · {msg}", 60) if msg else "Error"
        return f"{label}…"

    def _refresh_tray(self, rebuild_menu: bool = False) -> None:
        icon = self.icon
        if icon is None:
            return
        try:
            icon.icon = self._tray_image()
            icon.title = self._tooltip()
            if rebuild_menu:
                icon.menu = self._build_menu()  # pystray's setter calls update_menu()
            else:
                icon.update_menu()
        except Exception:
            log.debug("tray refresh failed", exc_info=True)

    def _set_config_action(self, key: str, value: Any) -> Callable[..., None]:
        def action(icon: Any = None, item: Any = None) -> None:
            self.store.update(**{key: value})

        return action

    def _is_config_checker(self, key: str, value: Any) -> Callable[[Any], bool]:
        def checked(item: Any) -> bool:
            return self.store.get(key) == value

        return checked

    def _paste_action(self, text: str) -> Callable[..., None]:
        def action(icon: Any = None, item: Any = None) -> None:
            self.paste_text(text)

        return action

    def _build_menu(self) -> Any:
        import pystray

        Item, Menu = pystray.MenuItem, pystray.Menu

        recent = [
            Item(_truncate(e.get("text", ""), 48), self._paste_action(e.get("text", "")))
            for e in self._history_items(RECENT_IN_MENU)
            if e.get("text")
        ] or [Item("Nothing yet", None, enabled=False)]

        models = [
            Item(f"{m['label']}  ·  {m['size']}", self._set_config_action("model", m["id"]),
                 checked=self._is_config_checker("model", m["id"]), radio=True)
            for m in MODELS
        ]
        mics = [Item("System default", self._set_config_action("input_device", None),
                     checked=self._is_config_checker("input_device", None), radio=True)]
        mics += [
            Item(_truncate(name, 48), self._set_config_action("input_device", name),
                 checked=self._is_config_checker("input_device", name), radio=True)
            for name in self.input_devices()
        ]

        def toggle_text(item: Any) -> str:
            return "Stop dictation" if self._recording else "Start dictation"

        def toggle_action(icon: Any = None, item: Any = None) -> None:
            threading.Thread(target=self.toggle, name="murmur-tray-toggle", daemon=True).start()

        def toggle_autostart(icon: Any = None, item: Any = None) -> None:
            self.store.update(start_with_windows=not self.store.get("start_with_windows"))

        def open_page(page: str) -> Callable[..., None]:
            def action(icon: Any = None, item: Any = None) -> None:
                self.open_settings(page)

            return action

        def quit_action(icon: Any = None, item: Any = None) -> None:
            self.quit()

        return Menu(
            Item(lambda item: self._status_line(), None, enabled=False),
            Item(toggle_text, toggle_action, default=True),
            Menu.SEPARATOR,
            Item("Recent", Menu(*recent)),
            Item("Copy last transcript", lambda icon, item: self.copy_last(),
                 enabled=lambda item: self._history_last() is not None),
            Menu.SEPARATOR,
            Item("Mode", Menu(
                Item("Toggle", self._set_config_action("mode", "toggle"),
                     checked=self._is_config_checker("mode", "toggle"), radio=True),
                Item("Push-to-talk", self._set_config_action("mode", "hold"),
                     checked=self._is_config_checker("mode", "hold"), radio=True),
            )),
            Item("Model", Menu(*models)),
            Item("Microphone", Menu(*mics)),
            Menu.SEPARATOR,
            Item("Settings…", open_page("settings")),
            Item("History…", open_page("history")),
            Item("Start with Windows", toggle_autostart,
                 checked=lambda item: bool(self.store.get("start_with_windows"))),
            Menu.SEPARATOR,
            Item("Quit", quit_action),
        )
