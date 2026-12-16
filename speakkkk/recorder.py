"""Microphone capture for speakkkk.

Records mono float32 audio into memory via a ``sounddevice`` callback stream,
reports a smoothed perceptual input level (~30 Hz) for the overlay meter,
enforces a maximum recording length, and resamples to the target rate when the
chosen device can't capture at it natively.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable

import numpy as np

try:  # PortAudio can be missing or broken on a machine; fail at start(), not import.
    import sounddevice as sd
except (ImportError, OSError) as _exc:  # pragma: no cover - environment dependent
    sd = None  # type: ignore[assignment]
    _SD_IMPORT_ERROR: Exception | None = _exc
else:
    _SD_IMPORT_ERROR = None

log = logging.getLogger(__name__)

__all__ = ["AudioRecorder", "RecorderError"]

# Level meter tuning.
LEVEL_FLOOR_DB = -60.0          # maps to 0.0
LEVEL_CEIL_DB = 0.0             # maps to 1.0
LEVEL_RATE_HZ = 30.0            # on_level call rate
ATTACK_S = 0.025                # rise time constant
RELEASE_S = 0.250               # fall time constant
BLOCK_S = 0.020                 # audio callback block length

# Host API preference when resolving / listing devices by name.
_HOSTAPI_PREFERENCE = ("Windows WASAPI", "MME", "Windows DirectSound", "Windows WDM-KS")
_VIRTUAL_INPUTS = ("microsoft sound mapper", "primary sound capture driver")

# PortAudio error codes we translate.
_PA_NO_DEVICE = -1
_PA_INVALID_CHANNEL_COUNT = -9998
_PA_INVALID_DEVICE = -9996
_PA_INVALID_SAMPLE_RATE = -9997
_PA_UNANTICIPATED_HOST_ERROR = -9999
_PA_DEVICE_UNAVAILABLE = -9985
_PA_BAD_IO_DEVICE_COMBINATION = -9993

MSG_NO_MIC = "No microphone found. Plug one in or check Windows Sound settings."
MSG_BLOCKED = ("Microphone is in use or blocked by Windows privacy settings "
               "(Settings > Privacy & security > Microphone).")
MSG_FORMAT = "The microphone doesn't support a usable audio format."
MSG_NO_AUDIO = "Audio system unavailable (PortAudio could not be loaded)."


class RecorderError(Exception):
    """Raised when the microphone can't be opened. ``str(err)`` is user-facing."""


# ── helpers ──────────────────────────────────────────────────────────────────

def _error_code(exc: BaseException) -> int | None:
    for arg in getattr(exc, "args", ())[1:]:
        if isinstance(arg, int):
            return arg
    return None


def _friendly_message(exc: BaseException) -> str:
    """Translate a PortAudio / sounddevice exception into a human message."""
    code = _error_code(exc)
    text = str(exc).lower()
    if code in (_PA_NO_DEVICE, _PA_INVALID_DEVICE) or any(
        s in text for s in ("querying device -1", "no default input", "invalid device",
                            "no input device", "no device")):
        return MSG_NO_MIC
    if code in (_PA_DEVICE_UNAVAILABLE, _PA_UNANTICIPATED_HOST_ERROR) or any(
        s in text for s in ("device unavailable", "unanticipated host error",
                            "access is denied", "access denied", "in use", "busy")):
        return MSG_BLOCKED
    if code in (_PA_INVALID_SAMPLE_RATE, _PA_INVALID_CHANNEL_COUNT) or any(
        s in text for s in ("invalid sample rate", "invalid number of channels",
                            "sample format")):
        return MSG_FORMAT
    return f"Couldn't open the microphone ({exc})."


def level_from_rms(rms: float) -> float:
    """Map an RMS amplitude (full scale = 1.0) to a 0..1 perceptual level via dBFS."""
    if not rms > 0.0 or not math.isfinite(rms):
        return 0.0
    db = 20.0 * math.log10(rms)
    x = (db - LEVEL_FLOOR_DB) / (LEVEL_CEIL_DB - LEVEL_FLOOR_DB)
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _lowpass_taps(cutoff: float, numtaps: int = 63) -> np.ndarray:
    """Hamming-windowed sinc low-pass; ``cutoff`` in cycles/sample (0..0.5)."""
    n = np.arange(numtaps, dtype=np.float64) - (numtaps - 1) / 2.0
    h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.hamming(numtaps)
    return (h / h.sum()).astype(np.float32)


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D audio from ``src_rate`` to ``dst_rate`` (float32 out).

    Downsampling applies an anti-alias FIR first, then decimates (integer
    ratio) or linearly interpolates (fractional ratio). Upsampling interpolates.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or audio.size == 0:
        return audio
    n_out = int(round(audio.size * dst_rate / src_rate))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x = audio
    if dst_rate < src_rate:
        cutoff = 0.45 * dst_rate / src_rate  # keep a little below the new Nyquist
        x = np.convolve(audio, _lowpass_taps(cutoff), mode="same").astype(np.float32, copy=False)
        if src_rate % dst_rate == 0:
            return np.ascontiguousarray(x[:: src_rate // dst_rate][:n_out], dtype=np.float32)
    t_out = np.arange(n_out, dtype=np.float64) * (src_rate / dst_rate)
    return np.interp(t_out, np.arange(x.size, dtype=np.float64), x).astype(np.float32)


def _hostapi_names() -> list[str]:
    return [h["name"] for h in sd.query_hostapis()]


def _input_devices() -> list[tuple[int, dict[str, Any], str]]:
    """``(index, info, hostapi_name)`` for every input-capable device."""
    apis = _hostapi_names()
    out = []
    for idx, info in enumerate(sd.query_devices()):
        if info.get("max_input_channels", 0) > 0:
            api = apis[info["hostapi"]] if 0 <= info["hostapi"] < len(apis) else ""
            out.append((idx, info, api))
    return out


def _api_rank(api: str) -> int:
    return _HOSTAPI_PREFERENCE.index(api) if api in _HOSTAPI_PREFERENCE else len(_HOSTAPI_PREFERENCE)


def _is_virtual(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(v) for v in _VIRTUAL_INPUTS)


def _resolve_device(name: str) -> int | None:
    """Find the device index for ``name`` (exact, then prefix, then substring)."""
    target = name.strip().lower()
    devices = sorted(_input_devices(), key=lambda d: _api_rank(d[2]))
    for match in (
        lambda n: n == target,
        # MME truncates names to 31 chars, so allow either side to be a prefix.
        lambda n: n.startswith(target) or target.startswith(n),
        lambda n: target in n,
    ):
        for idx, info, _api in devices:
            if match(info["name"].strip().lower()):
                return idx
    return None


# ── recorder ─────────────────────────────────────────────────────────────────

class AudioRecorder:
    """Thread-safe in-memory microphone recorder producing mono float32 audio."""

    def __init__(self, sample_rate: int = 16000, device: str | None = None,
                 on_level: Callable[[float], None] | None = None,
                 max_seconds: float = 300,
                 on_max_reached: Callable[[], None] | None = None) -> None:
        self.sample_rate = int(sample_rate)
        self.on_level = on_level
        self.max_seconds = max_seconds
        self.on_max_reached = on_max_reached
        self._device: str | None = device or None

        self._lock = threading.Lock()
        self._recording = False
        self._session = 0
        self._stream: Any = None
        self._stream_rate = self.sample_rate
        self._stream_channels = 1
        self._chunks: list[np.ndarray] = []
        self._captured = 0
        self._max_samples: int | None = None
        self._timer: threading.Timer | None = None
        self._t_start = 0.0
        self._t_stop = 0.0
        self._overflows = 0
        self._device_lost = False

        # Level meter state (touched only by the audio thread while recording).
        self._level = 0.0
        self._level_accum = 0.0
        self._level_interval = 1.0 / LEVEL_RATE_HZ
        self._level_error_logged = False

        # Resolved once so start() stays fast: MME's Sound Mapper follows the
        # current Windows default recording device even if it changes later.
        self._default_index: int | None = self._find_sound_mapper()

    # -- public API -----------------------------------------------------------

    def start(self) -> None:
        """Open the input stream and begin capturing. Raises :class:`RecorderError`."""
        with self._lock:
            if self._recording:
                log.debug("start() ignored: already recording")
                return
            if sd is None:
                raise RecorderError(MSG_NO_AUDIO) from _SD_IMPORT_ERROR

            self._session += 1
            self._chunks = []
            self._captured = 0
            self._overflows = 0
            self._device_lost = False
            self._level = 0.0
            self._level_accum = 0.0
            self._level_error_logged = False

            stream, rate, channels = self._open_stream(self._session)
            self._stream, self._stream_rate, self._stream_channels = stream, rate, channels
            ms = self.max_seconds
            self._max_samples = int(ms * rate) if ms and ms > 0 else None
            self._recording = True
            self._t_start = time.monotonic()
            self._t_stop = 0.0
            try:
                stream.start()
            except Exception as exc:
                self._recording = False
                self._stream = None
                self._close_stream(stream)
                log.warning("could not start input stream: %s", exc)
                raise RecorderError(_friendly_message(exc)) from exc

            if self._max_samples is not None:
                timer = threading.Timer(float(ms), self._max_reached, args=(self._session,))
                timer.daemon = True
                timer.name = "speakkkk-max-record"
                self._timer = timer
                timer.start()
            log.debug("recording started (%d Hz, %d ch, device=%r)", rate, channels, self._device)

    def stop(self) -> np.ndarray:
        """Stop capturing and return 1-D float32 audio at ``sample_rate`` (may be empty)."""
        with self._lock:
            chunks, rate = self._finish()
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        if rate != self.sample_rate:
            audio = resample(audio, rate, self.sample_rate)
        return audio

    def snapshot(self, since_seconds: float = 0.0) -> tuple[np.ndarray, float]:
        """Audio captured so far, without stopping: ``(audio @ sample_rate, start_s)``.

        With ``since_seconds`` > 0 only audio from roughly that point onwards is
        returned (rounded down to a block boundary); ``start_s`` is where the
        returned audio begins, in seconds from the start of the recording. Cheap
        enough to call several times a second (live captions).
        """
        chunks = list(self._chunks)  # the audio thread only appends; a copy is consistent
        rate = self._stream_rate
        if not chunks:
            return np.zeros(0, dtype=np.float32), 0.0
        total = sum(c.size for c in chunks)
        skip = int(max(0.0, since_seconds) * rate)
        start = 0
        if skip > 0:
            for i, c in enumerate(chunks):
                if start + c.size > skip:
                    chunks = chunks[i:]
                    break
                start += c.size
            else:
                return np.zeros(0, dtype=np.float32), total / rate
        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        if rate != self.sample_rate:
            audio = resample(audio, rate, self.sample_rate)
        return audio, start / rate

    def cancel(self) -> None:
        """Stop capturing and discard the audio."""
        with self._lock:
            self._finish()

    def set_device(self, name: str | None) -> None:
        """Select the input device by name (``None`` = system default); applies on next start."""
        with self._lock:
            self._device = name or None

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def elapsed(self) -> float:
        """Seconds since start (frozen at the stop time once stopped)."""
        if self._recording:
            return time.monotonic() - self._t_start
        if self._t_start and self._t_stop:
            return self._t_stop - self._t_start
        return 0.0

    @staticmethod
    def list_input_devices() -> list[str]:
        """Unique, human-readable input device names (WASAPI names preferred)."""
        if sd is None:
            return []
        try:
            devices = _input_devices()
        except Exception as exc:
            log.warning("could not enumerate input devices: %s", exc)
            return []
        apis = {api for _i, _d, api in devices}
        preferred = next((a for a in _HOSTAPI_PREFERENCE if a in apis), None)
        if preferred is None:
            chosen = devices
        else:
            chosen = [d for d in devices if d[2] == preferred]
        names: list[str] = []
        seen: set[str] = set()
        for _idx, info, _api in chosen:
            name = str(info["name"]).strip()
            if not name or _is_virtual(name) or name.lower() in seen:
                continue
            seen.add(name.lower())
            names.append(name)
        return names

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _find_sound_mapper() -> int | None:
        if sd is None:
            return None
        try:
            for idx, info, api in _input_devices():
                if api == "MME" and info["name"].lower().startswith("microsoft sound mapper"):
                    return idx
        except Exception as exc:  # pragma: no cover - environment dependent
            log.debug("sound mapper lookup failed: %s", exc)
        return None

    def _open_stream(self, session: int) -> tuple[Any, int, int]:
        """Create (not start) an InputStream, falling back to native rate/channels."""
        index: int | None
        if self._device:
            try:
                index = _resolve_device(self._device)
            except Exception as exc:
                raise RecorderError(_friendly_message(exc)) from exc
            if index is None:
                log.warning("input device %r not found; using system default", self._device)
                index = self._default_index
        else:
            index = self._default_index

        attempts: list[tuple[int, int]] = [(self.sample_rate, 1)]
        info: dict[str, Any] | None = None
        last_exc: Exception | None = None
        tried: set[tuple[int, int]] = set()
        i = 0
        while i < len(attempts):
            rate, channels = attempts[i]
            i += 1
            if (rate, channels) in tried:
                continue
            tried.add((rate, channels))
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    blocksize=max(64, int(rate * BLOCK_S)),
                    device=index,
                    channels=channels,
                    dtype="float32",
                    latency="low",
                    callback=self._make_callback(session, rate, channels),
                )
                return stream, rate, channels
            except Exception as exc:
                log.debug("InputStream(%s Hz, %s ch, device=%r) failed: %s", rate, channels, index, exc)
                # Prefer reporting the most meaningful failure, not a later format retry.
                if last_exc is None or _friendly_message(last_exc) not in (MSG_NO_MIC, MSG_BLOCKED):
                    last_exc = exc
                if _friendly_message(exc) == MSG_NO_MIC:
                    break
                if info is None:  # learn native format and queue fallbacks
                    try:
                        info = dict(sd.query_devices(index if index is not None else None, "input"))
                    except Exception as qexc:
                        raise RecorderError(_friendly_message(qexc)) from qexc
                    native = int(info.get("default_samplerate") or 48000)
                    max_ch = max(1, int(info.get("max_input_channels") or 1))
                    attempts += [(native, 1), (self.sample_rate, max_ch), (native, max_ch)]
        assert last_exc is not None
        log.warning("could not open microphone: %s", last_exc)
        raise RecorderError(_friendly_message(last_exc)) from last_exc

    def _make_callback(self, session: int, rate: int,
                       channels: int) -> Callable[[np.ndarray, int, Any, Any], None]:
        level_dt = 1.0 / rate
        att_coef = ATTACK_S * rate
        rel_coef = RELEASE_S * rate

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            try:
                if status:
                    self._overflows += 1
                    log.debug("input stream status: %s", status)
                if not self._recording or session != self._session:
                    return
                block = indata[:, 0] if channels == 1 else indata.mean(axis=1)
                block = np.array(block, dtype=np.float32, copy=True)
                limit = self._max_samples
                if limit is not None:
                    room = limit - self._captured
                    if room <= 0:
                        block = block[:0]
                    elif block.size > room:
                        block = block[:room]
                if block.size:
                    self._chunks.append(block)
                    self._captured += block.size

                cb = self.on_level
                if cb is None or frames <= 0:
                    return
                rms = float(np.sqrt(np.mean(np.square(indata, dtype=np.float32)))) if indata.size else 0.0
                target = level_from_rms(rms)
                tau = att_coef if target > self._level else rel_coef
                alpha = 1.0 - math.exp(-frames / tau)
                self._level += alpha * (target - self._level)
                self._level_accum += frames * level_dt
                if self._level_accum >= self._level_interval:
                    self._level_accum = min(self._level_accum - self._level_interval,
                                            self._level_interval)
                    try:
                        cb(self._level)
                    except Exception:
                        if not self._level_error_logged:
                            self._level_error_logged = True
                            log.exception("on_level callback failed (further errors suppressed)")
            except Exception:  # never let an exception escape into PortAudio
                log.debug("audio callback error", exc_info=True)

        return callback

    def _finish(self) -> tuple[list[np.ndarray], int]:
        """Tear down the current recording. Caller holds the lock."""
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
        if not self._recording and self._stream is None:
            return [], self._stream_rate
        self._recording = False
        self._t_stop = time.monotonic()
        stream, self._stream = self._stream, None
        if stream is not None:
            self._close_stream(stream)
        chunks, self._chunks = self._chunks, []
        if self._overflows:
            log.debug("recording had %d stream status events", self._overflows)
        log.debug("recording stopped after %.2fs (%d samples @ %d Hz)",
                  self._t_stop - self._t_start, self._captured, self._stream_rate)
        return chunks, self._stream_rate

    def _close_stream(self, stream: Any) -> None:
        """Stop and close a stream, tolerating a device that vanished mid-recording."""
        try:
            stream.stop()
        except Exception as exc:
            self._device_lost = True
            log.warning("input stream stop failed (device removed?): %s", exc)
            try:
                stream.abort()
            except Exception:
                pass
        try:
            stream.close()
        except Exception as exc:
            log.debug("input stream close failed: %s", exc)

    def _max_reached(self, session: int) -> None:
        """Timer thread: fire ``on_max_reached`` once for the matching session."""
        with self._lock:
            if not self._recording or session != self._session:
                return
            self._timer = None
        log.info("maximum recording length (%.0fs) reached", self.max_seconds)
        cb = self.on_max_reached
        if cb is not None:
            try:
                cb()
            except Exception:
                log.exception("on_max_reached callback failed")
