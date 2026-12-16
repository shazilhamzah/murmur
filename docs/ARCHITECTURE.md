# speakkkk v2 — architecture contract

This is the agreed contract between modules. Each module is owned by one
builder; **code against these interfaces exactly**, and don't edit files you
don't own. Windows-only app, Python 3.10+ (dev box runs 3.14).
`speakkkk/config.py` is already written: read it, don't change it.

## Product

Local, private voice dictation for Windows. Press a global hotkey, speak, and
the text lands in whatever input is focused (VS Code AI chats, terminals,
browsers, anything). Runs in the tray. No cloud.

## Modules and interfaces

```
run.py / speakkkk/__main__.py  → entry (python run.py | python -m speakkkk | `speakkkk` script)
speakkkk/
  config.py        ✅ Config dataclass, ConfigStore, paths (config_dir, history_path, log_path, cache_dir), MODELS
  app.py           orchestrator: state machine, hotkeys (toggle + hold), tray, wiring, logging, single instance
  autostart.py     HKCU Run-key start-with-Windows: is_enabled() -> bool, set_enabled(bool) -> None
  recorder.py      AudioRecorder
  sounds.py        play(name)
  transcriber.py   Transcriber
  postprocess.py   process(text, cfg) -> str
  injector.py      TextInjector
  history.py       History
  overlay.py       Overlay (floating status pill; grows into a live caption card)
  live.py          LiveCaptioner: re-transcribes the recording back to back while you speak
  install.py       desktop shortcut + start at login (python -m speakkkk --install)
  icons.py         tray icon images
  theme.py         design tokens as Python constants (shared by overlay + icons)
  ui/              settings & history window (local web UI)
tests/             pytest, no mic/GPU/network needed
```

### recorder.py
```python
class AudioRecorder:
    def __init__(self, sample_rate: int = 16000, device: str | None = None,
                 on_level: Callable[[float], None] | None = None,
                 max_seconds: float = 300, on_max_reached: Callable[[], None] | None = None): ...
    def start(self) -> None            # opens the stream and begins capture; raises RecorderError (with a human message) if no mic
    def stop(self) -> np.ndarray       # 1-D float32 @ sample_rate; empty array if nothing captured
    def cancel(self) -> None           # stop and discard
    def set_device(self, name: str | None) -> None
    @property is_recording -> bool
    @property elapsed -> float         # seconds since start
    @staticmethod
    def list_input_devices() -> list[str]   # unique human-readable input names
class RecorderError(Exception): ...
```
- `on_level(x)` gets a 0..1 perceptual level (RMS→dBFS mapped, smoothed) ~30×/s **from the audio thread**; callers must be thread-safe.
- `on_max_reached` fires once (from a non-audio thread) when `max_seconds` hits.
- Device by name, resampling handled if the device can't do 16 kHz natively.

### sounds.py
```python
def play(name: Literal["start", "stop", "done", "error", "cancel"]) -> None   # non-blocking, never raises
def set_enabled(enabled: bool) -> None
```
Soft, short, modern synthesized chimes (not the old harsh `winsound.Beep`).

### transcriber.py
```python
class Transcriber:
    def __init__(self, model_size: str = "tiny.en", device: str = "auto",
                 compute_type: str = "auto", language: str = "en", cpu_threads: int = 0): ...
    def transcribe(self, audio: np.ndarray, initial_prompt: str | None = None) -> str
    def warmup(self) -> None
    model_size: str; device: str; compute_type: str   # resolved values (after auto)
```
- `device="auto"` → CUDA if ctranslate2 reports a CUDA device, else CPU; `compute_type="auto"` → float16 on CUDA, int8 on CPU.
- Falls back to CPU/int8 if CUDA load fails.
- `language="auto"` lets the model detect it (ignored for `.en` models).

### postprocess.py
```python
def process(text: str, cfg: Config) -> str          # pure, deterministic, heavily unit-tested
def build_initial_prompt(cfg: Config) -> str | None # vocabulary → whisper prompt
```
Order: fillers → voice commands → replacements → whitespace/punctuation cleanup → capitalization → trailing space.

### injector.py
```python
class TextInjector:
    def __init__(self, method: str = "paste", restore_clipboard: bool = True): ...
    def inject(self, text: str) -> None
    method: str; restore_clipboard: bool    # mutable at runtime
```
Win32 via ctypes. Paste mode must keep the transcript out of Win+V clipboard history and must not overwrite a clipboard the user changed in the meantime.

### history.py
```python
class History:
    def __init__(self, path: Path, max_items: int = 500): ...
    def add(self, text: str, *, duration_s: float, latency_s: float, model: str) -> dict
    def items(self, limit: int | None = None) -> list[dict]   # newest first
    def last(self) -> dict | None
    def delete(self, entry_id: str) -> None
    def clear(self) -> None
    def stats(self) -> dict    # {"count", "words", "audio_seconds", "avg_latency_s", "words_today"}
    max_items: int
```
Entry: `{"id", "ts" (ISO 8601), "text", "words", "duration_s", "latency_s", "model"}`. JSONL, thread-safe, survives a corrupted line.

### overlay.py
```python
class Overlay:
    def __init__(self, position: str = "bottom", theme: str = "dark"): ...
    def start(self) -> None                 # spins up its own UI thread; idempotent
    def show_recording(self, hotkey_hint: str = "") -> None
    def set_level(self, level: float) -> None   # 0..1, called ~30×/s from any thread
    def show_transcribing(self) -> None
    def show_done(self, text: str) -> None  # brief confirmation, then auto-hide
    def show_error(self, message: str) -> None   # auto-hide
    def show_message(self, message: str) -> None # neutral info (e.g. "Loading model…"), auto-hide
    def set_caption(self, text: str) -> None     # full live transcript so far; cleared by show_recording/done/error/message/hide
    def hide(self) -> None
    def set_position(self, position: str) -> None
    def set_theme(self, theme: str) -> None
    def stop(self) -> None
```
All methods thread-safe and non-blocking. The window must **never take focus** and is click-through.

### icons.py
```python
def tray_icon(state: Literal["idle", "recording", "transcribing", "loading", "error"], theme: str = "dark") -> PIL.Image.Image
```

### ui/ (settings + history window)
```python
class SettingsUI:
    def __init__(self, store: ConfigStore, history: History,
                 get_status: Callable[[], dict], actions: dict[str, Callable[..., Any]]): ...
    def open(self, page: str = "settings") -> None    # "settings" | "history" | "about"; idempotent, non-blocking
    def close(self) -> None
```
`get_status()` returns `{"state": "idle|recording|transcribing|loading|error", "model": str, "device": str, "compute_type": str, "model_loaded": bool, "version": str, "message": str|None}`.
`actions` keys the app supplies: `"toggle"`, `"reload_model"`, `"copy_text"(text)`, `"paste_text"(text)`, `"open_config_folder"`, `"list_input_devices"` → list[str], `"test_sound"`.
Config edits go through `store.update(...)`; the app subscribes and applies them live.

## Design language — "clean, modern as hell"

Google Antigravity-inspired: quiet dark surfaces, generous spacing, one calm
accent, hairline borders, soft depth, smooth motion. No emoji in the UI, no
neon glows, no gradient text, no clutter.

| Token | Dark | Light |
|---|---|---|
| bg | `#0B0C0E` | `#F8F9FA` |
| surface | `#131418` | `#FFFFFF` |
| surface-2 (raised / hover) | `#1B1D22` | `#F1F3F4` |
| border (hairline) | `rgba(255,255,255,0.08)` | `rgba(0,0,0,0.08)` |
| text | `#E8EAED` | `#1F1F1F` |
| text-muted | `#9AA0A6` | `#5F6368` |
| accent | `#8AB4F8` | `#1A73E8` |
| recording | `#F28B82` | `#D93025` |
| processing | `#FDD663` → use accent shimmer instead where possible | |
| success | `#81C995` | `#1E8E3E` |
| danger | `#F28B82` | `#D93025` |

- Type: `Segoe UI Variable Display` / `Segoe UI Variable Text` → `Segoe UI` → `Inter` → system-ui. Numbers tabular. Mono: `Cascadia Code`, `Consolas`.
- Radius: 8 controls · 12 cards · 999 pills. Spacing on a 4 px grid.
- Motion: 120–220 ms, ease-out `cubic-bezier(.2,.8,.2,1)`; respect reduced motion.
- `speakkkk/theme.py` mirrors these tokens as Python constants for PIL-rendered UI.
