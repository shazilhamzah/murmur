"""Soft synthesized UI chimes.

Short, quiet, modern cues generated with numpy, written once as 16-bit WAV
files into ``cache_dir()/sounds`` and played asynchronously with ``winsound``.
Nothing here blocks or raises: failures are logged and ignored.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import wave
from pathlib import Path
from typing import Literal

import numpy as np

from speakkkk import config

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows
    winsound = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

__all__ = ["play", "set_enabled", "is_enabled", "prepare", "SOUND_NAMES"]

SoundName = Literal["start", "stop", "done", "error", "cancel"]
SOUND_NAMES: tuple[str, ...] = ("start", "stop", "done", "error", "cancel")

SAMPLE_RATE = 44100
SOUNDS_VERSION = 1              # bump to force regeneration after changing the designs
_VERSION_FILE = "VERSION"

# A partial for warmth: (harmonic multiple, relative amplitude).
_WARM = ((1.0, 1.0), (2.0, 0.22), (3.0, 0.06))
_BRIGHT = ((1.0, 1.0), (2.0, 0.30), (4.0, 0.05))

_enabled = True
_lock = threading.Lock()
_ready_dir: Path | None = None


# ── synthesis ────────────────────────────────────────────────────────────────

def _note(freq: float, length_s: float, decay_s: float, partials=_WARM,
          attack_s: float = 0.006) -> np.ndarray:
    """One plucked/bell-like note: harmonic sine stack, quick attack, exp decay."""
    n = max(1, int(length_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave_ = np.zeros(n)
    for mult, amp in partials:
        # Upper partials decay faster, which keeps the tail soft and round.
        wave_ += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t * (mult - 1) * 18.0)
    env = np.exp(-t / decay_s)
    a = max(1, int(attack_s * SAMPLE_RATE))
    env[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    return wave_ * env


def _mix(total_s: float, notes: list[tuple[float, np.ndarray, float]]) -> np.ndarray:
    """Place ``(offset_s, samples, gain)`` notes on a timeline."""
    out = np.zeros(int(total_s * SAMPLE_RATE))
    for offset, samples, gain in notes:
        i = int(offset * SAMPLE_RATE)
        seg = samples[: max(0, out.size - i)]
        out[i:i + seg.size] += gain * seg
    return out


def _finish(x: np.ndarray, peak_dbfs: float) -> np.ndarray:
    """Normalize to a peak level and fade both edges to avoid clicks."""
    peak = float(np.max(np.abs(x))) or 1.0
    x = x * (10 ** (peak_dbfs / 20.0) / peak)
    fade_in = min(x.size, int(0.002 * SAMPLE_RATE))
    fade_out = min(x.size, int(0.015 * SAMPLE_RATE))
    if fade_in:
        x[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    if fade_out:
        x[-fade_out:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade_out)))
    return x


def synthesize(name: str) -> np.ndarray:
    """Return the float waveform (-1..1) for a cue name."""
    if name == "start":    # gentle rising fifth
        x = _mix(0.17, [(0.000, _note(659.25, 0.17, 0.060), 0.8),
                        (0.055, _note(987.77, 0.115, 0.050), 1.0)])
        return _finish(x, -18.0)
    if name == "stop":     # mirrored falling fifth
        x = _mix(0.17, [(0.000, _note(987.77, 0.17, 0.050), 0.9),
                        (0.055, _note(659.25, 0.115, 0.060), 1.0)])
        return _finish(x, -18.0)
    if name == "done":     # tiny bright pluck
        x = _mix(0.075, [(0.0, _note(1567.98, 0.075, 0.018, _BRIGHT, attack_s=0.002), 1.0)])
        return _finish(x, -20.0)
    if name == "error":    # low soft double pulse
        pulse = _note(311.13, 0.09, 0.040, attack_s=0.008)
        x = _mix(0.22, [(0.000, pulse, 1.0), (0.120, pulse, 0.85)])
        return _finish(x, -17.0)
    if name == "cancel":   # short descending minor third
        x = _mix(0.13, [(0.000, _note(739.99, 0.13, 0.035), 0.9),
                        (0.045, _note(622.25, 0.085, 0.035), 1.0)])
        return _finish(x, -20.0)
    raise ValueError(f"unknown sound {name!r}")


def wav_bytes(samples: np.ndarray) -> bytes:
    """Encode float samples as a mono 16-bit PCM WAV."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ── files ────────────────────────────────────────────────────────────────────

def sounds_dir() -> Path:
    return config.cache_dir() / "sounds"


def _ensure_files() -> Path:
    """Generate the WAV set if missing or out of date; return its directory."""
    global _ready_dir
    directory = sounds_dir()
    with _lock:
        if _ready_dir == directory and all((directory / f"{n}.wav").exists() for n in SOUND_NAMES):
            return directory
        directory.mkdir(parents=True, exist_ok=True)
        version_file = directory / _VERSION_FILE
        try:
            current = version_file.read_text(encoding="ascii").strip()
        except OSError:
            current = ""
        stale = current != str(SOUNDS_VERSION)
        for name in SOUND_NAMES:
            path = directory / f"{name}.wav"
            if stale or not path.exists():
                tmp = path.with_suffix(".wav.tmp")
                tmp.write_bytes(wav_bytes(synthesize(name)))
                os.replace(tmp, path)
        if stale:
            version_file.write_text(str(SOUNDS_VERSION), encoding="ascii")
        _ready_dir = directory
        return directory


def prepare() -> None:
    """Pre-generate the sound files (optional; ``play`` does this lazily). Never raises."""
    try:
        _ensure_files()
    except Exception:
        log.exception("could not prepare sound files")


# ── public API ───────────────────────────────────────────────────────────────

def set_enabled(enabled: bool) -> None:
    """Turn all cues on or off."""
    global _enabled
    _enabled = bool(enabled)


def is_enabled() -> bool:
    return _enabled


def play(name: SoundName) -> None:
    """Play a cue asynchronously. Non-blocking; never raises."""
    if not _enabled:
        return
    try:
        if name not in SOUND_NAMES:
            log.warning("unknown sound %r", name)
            return
        if winsound is None:
            return
        path = _ensure_files() / f"{name}.wav"
        winsound.PlaySound(str(path),
                           winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
    except Exception:
        log.warning("could not play sound %r", name, exc_info=True)
