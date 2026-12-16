"""Speech-to-text with faster-whisper, tuned for dictation latency.

Dictation clips are short (a few seconds) and the user is waiting, so the
pipeline is built around the time between "stop" and "text appears":

* **Cheap pre-checks.** Clips under 0.25 s, with no frame above about
  -50 dBFS, or holding only steady noise (fan, hum, hiss: under 4 dB of
  frame-level dynamics) never reach the model and return ``""``. Whisper makes things up on
  silence ("Thank you.", "you"), and running it costs a full encoder pass.
* **Energy-gate trimming instead of VAD for short clips.** A 20 ms RMS gate
  cuts leading and trailing silence (with 300 ms padding) in well under a
  millisecond. Silero VAD is only turned on for long clips (> 20 s), where
  dropping long pauses really saves decoding work and cuts down on
  hallucination in gaps.
* **Greedy, single-pass decoding.** ``beam_size=1``, ``best_of=1``,
  ``condition_on_previous_text=False`` and, for clips that fit in one 30 s
  window, ``without_timestamps=True`` (fewer tokens to decode). Short clips
  use a single temperature (0.0), so the fallback ladder never runs again. A
  failed compression or logprob check on a few seconds of speech nearly
  always means noise or hallucination, and decoding it again at a higher
  temperature adds latency without making it better. Long clips (> 10 s)
  keep a short ladder (0.0, 0.4, 0.8) because repetition loops can happen
  there and the fallback is the cure. Either way the fallback costs nothing
  unless a check fails.
* **Gain normalisation.** Quiet input (peak under -10.5 dBFS) is scaled up to
  -3 dBFS peak, with the gain capped at +30 dB, which helps the small models
  noticeably.
* **Warmup.** ``warmup()`` runs one inference on a second of faint noise, so
  CTranslate2's lazy initialisation (allocators, oneDNN/cuBLAS kernels) is
  not paid on the first real dictation.
* **Offline-first model loading.** The local Hugging Face cache is tried
  first (``local_files_only``), so startup does not do a network round-trip
  (or wait for a timeout when offline). It only downloads on a cache miss.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any

import numpy as np

try:  # imported at module level so tests can monkeypatch ``transcriber.WhisperModel``
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover - surfaced when a Transcriber is created
    WhisperModel = None  # type: ignore[assignment]

try:
    import ctranslate2
except Exception:  # pragma: no cover
    ctranslate2 = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# Pre-check / trimming parameters
MIN_DURATION_S = 0.25            # shorter than this: not a dictation
FRAME = 320                      # 20 ms analysis frames @ 16 kHz
SILENCE_RMS = 10 ** (-50 / 20)   # no frame louder than -50 dBFS: silence
GATE_FLOOR_RMS = 10 ** (-56 / 20)
MIN_VOICED_S = 0.10              # less voiced audio than this (a key click): silence
TRIM_PAD_S = 0.30                # padding kept around detected speech
STATIONARY_RATIO = 1.6           # p95/p10 frame RMS below ~4 dB: steady noise, not speech
WEAK_SIGNAL_RMS = 10 ** (-40 / 20)
WEAK_VOICED_S = 0.40

# Normalisation
NORMALIZE_BELOW_PEAK = 10 ** (-10.5 / 20)
TARGET_PEAK = 10 ** (-3 / 20)
MAX_GAIN = 10 ** (30 / 20)

# Decoding policy thresholds (seconds of trimmed audio)
VAD_MIN_S = 20.0                 # use Silero VAD only above this
LONG_CLIP_S = 10.0               # temperature fallback ladder above this
SINGLE_WINDOW_S = 28.0           # without_timestamps only when it fits one 30 s window

# Whole-output phrases Whisper tends to invent on silence or noise. Compared
# after lowercasing and stripping punctuation.
HALLUCINATIONS = frozenset({
    "you", "thank you", "thank you very much", "thank you so much", "thanks",
    "thanks for watching", "thank you for watching", "thanks for listening",
    "thank you for listening", "please subscribe", "subscribe",
    "like and subscribe", "bye", "bye bye", "the end", "so",
    "subtitles by the amara org community", "transcription by castingwords",
})
# Non-speech annotations: never dictation, always removed.
_ANNOTATION_RE = re.compile(
    r"\[(?:blank_audio|music|silence|applause|laughter|noise|inaudible|sound)[^\]]*\]"
    r"|\((?:music|silence|applause|laughter|noise|inaudible|sound)[^)]*\)"
    r"|\*(?:music|silence|applause|laughter|noise)\*"
    r"|[♪♫♬]+",
    re.IGNORECASE,
)
_NORM_RE = re.compile(r"[^a-z0-9 ]+")


# ── Resolution helpers (module-level so they are unit-testable) ──────────────

def cuda_available() -> bool:
    if ctranslate2 is None:
        return False
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # broken driver / missing DLLs
        return False


def resolve_device(device: str) -> str:
    device = (device or "auto").lower()
    if device == "auto":
        return "cuda" if cuda_available() else "cpu"
    return device


def _supported_compute_types(device: str) -> set[str]:
    if ctranslate2 is None:
        return set()
    try:
        return set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        return set()


def resolve_compute_type(device: str, compute_type: str) -> str:
    compute_type = (compute_type or "auto").lower()
    if compute_type not in ("auto", "default"):
        return compute_type
    if device == "cuda":
        supported = _supported_compute_types("cuda")
        for candidate in ("float16", "int8_float16", "int8", "float32"):
            if candidate in supported:
                return candidate
        return "float16"
    return "int8"


def default_cpu_threads() -> int:
    """Threads for CPU inference when the config says 0.

    ``os.cpu_count()`` counts logical processors; with SMT, half of that is
    about the physical core count, and CTranslate2's GEMMs do not gain from
    hyperthreads. Past about 8 threads, Whisper's small decoder steps stop
    getting faster (synchronisation overhead wins), and leaving cores free
    keeps the foreground app the user is typing into responsive.
    """
    return max(1, min((os.cpu_count() or 2) // 2, 8))


def is_english_only(model_size: str) -> bool:
    name = os.path.basename(str(model_size).rstrip("/\\")).lower()
    return name.endswith(".en") or name.endswith("-en") or name.endswith("_en")


def _resolve_model_path(model_size: str, download_root: str | None = None) -> str:
    """Local path for a model, trying the cache before the network."""
    if os.path.isdir(model_size):
        return model_size
    from faster_whisper.utils import download_model

    try:
        return download_model(model_size, output_dir=download_root,
                              local_files_only=True, cache_dir=None)
    except Exception:
        log.info("model %s not in local cache; downloading", model_size)
        return download_model(model_size, output_dir=download_root)


# ── Audio helpers ────────────────────────────────────────────────────────────

def _to_mono_float32(audio: Any) -> np.ndarray:
    a = np.asarray(audio)
    if a.ndim > 1:
        # (frames, channels) or (channels, frames): average the short axis
        a = a.mean(axis=int(np.argmin(a.shape)))
    if a.dtype.kind in "iu":
        info = np.iinfo(a.dtype)
        a = a.astype(np.float32) / float(max(abs(info.min), info.max))
    return np.ascontiguousarray(a, dtype=np.float32).reshape(-1)


def _frame_rms(audio: np.ndarray) -> np.ndarray:
    n = audio.size // FRAME
    if n == 0:
        return np.sqrt(np.mean(np.square(audio, dtype=np.float64))).reshape(1) if audio.size else np.zeros(1)
    frames = audio[: n * FRAME].reshape(n, FRAME).astype(np.float64)
    return np.sqrt(np.mean(frames * frames, axis=1))


def analyze(audio: np.ndarray) -> dict[str, Any]:
    """Energy analysis: silence verdict, voiced duration, trim bounds."""
    rms = _frame_rms(audio)
    max_rms = float(rms.max()) if rms.size else 0.0
    noise = float(np.percentile(rms, 10)) if rms.size else 0.0
    gate = max(GATE_FLOOR_RMS, noise * 3.0, max_rms * 0.02)
    gate = min(gate, max_rms * 0.25) if max_rms > 0 else GATE_FLOOR_RMS
    voiced = rms > gate if max_rms > 0 else np.zeros_like(rms, dtype=bool)
    voiced_s = float(voiced.sum()) * FRAME / SAMPLE_RATE
    # Speech has syllable gaps (>15 dB of frame-to-frame dynamics). Fans, hum
    # and hiss are flat, so skip them without paying for a decode.
    stationary = rms.size >= 10 and float(np.percentile(rms, 95)) < max(noise, 1e-9) * STATIONARY_RATIO
    silent = max_rms < SILENCE_RMS or voiced_s < MIN_VOICED_S or stationary
    start, end = 0, audio.size
    if not silent and voiced.any():
        idx = np.flatnonzero(voiced)
        pad = int(TRIM_PAD_S * SAMPLE_RATE)
        start = max(0, int(idx[0]) * FRAME - pad)
        end = min(audio.size, (int(idx[-1]) + 1) * FRAME + pad)
    return {"max_rms": max_rms, "voiced_s": voiced_s, "silent": silent, "stationary": stationary,
            "start": start, "end": end}


def normalize(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 0.0:
        return audio
    if peak < NORMALIZE_BELOW_PEAK or peak > 1.0:
        gain = min(TARGET_PEAK / peak, MAX_GAIN)
        return (audio * np.float32(gain)).astype(np.float32, copy=False)
    return audio


_REDACTION_RE = re.compile(r"[\u2580-\u259f]+")  # "██████": redaction blocks from training data


def clean_annotations(text: str) -> str:
    text = _REDACTION_RE.sub(" ", _ANNOTATION_RE.sub(" ", text))
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def is_hallucination(text: str) -> bool:
    norm = " ".join(_NORM_RE.sub(" ", text.lower()).split())
    return norm in HALLUCINATIONS


# ── Transcriber ──────────────────────────────────────────────────────────────

class Transcriber:
    """faster-whisper wrapper. ``transcribe`` is thread-safe (serialised by a lock)."""

    def __init__(self, model_size: str = "tiny.en", device: str = "auto",
                 compute_type: str = "auto", language: str = "en", cpu_threads: int = 0,
                 download_root: str | None = None) -> None:
        if WhisperModel is None:
            raise RuntimeError("faster-whisper is not installed")
        self.model_size = model_size
        self.cpu_threads = int(cpu_threads) if cpu_threads and cpu_threads > 0 else default_cpu_threads()
        self._lock = threading.RLock()
        self._requested_language = (language or "auto").strip().lower()
        self.last_stats: dict[str, Any] = {}

        model_path = _resolve_model_path(model_size, download_root)
        self._model_path = model_path

        self.device = resolve_device(device)
        self.compute_type = resolve_compute_type(self.device, compute_type)
        t0 = time.perf_counter()
        try:
            self._model = self._load(self.device, self.compute_type)
        except Exception as exc:
            if self.device == "cpu":
                raise
            log.warning("could not load %s on %s/%s (%s); falling back to cpu/int8",
                        model_size, self.device, self.compute_type, exc)
            self.device, self.compute_type = "cpu", "int8"
            self._model = self._load(self.device, self.compute_type)
        log.info("loaded whisper %s on %s/%s (%d cpu threads) in %.2fs", model_size,
                 self.device, self.compute_type, self.cpu_threads, time.perf_counter() - t0)

        multilingual = getattr(getattr(self._model, "model", None), "is_multilingual", None)
        english_only = is_english_only(model_size) or multilingual is False
        if english_only:
            self.language: str | None = "en"
        elif self._requested_language in ("", "auto"):
            self.language = None
        else:
            self.language = self._requested_language

    # -- internals ------------------------------------------------------------

    def _load(self, device: str, compute_type: str):
        return WhisperModel(self._model_path, device=device, compute_type=compute_type,
                            cpu_threads=self.cpu_threads, num_workers=1)

    def _fallback_to_cpu(self, exc: Exception) -> None:
        log.warning("CUDA inference failed (%s); reloading %s on cpu/int8", exc, self.model_size)
        self.device, self.compute_type = "cpu", "int8"
        self._model = self._load("cpu", "int8")

    def _options(self, duration_s: float, initial_prompt: str | None) -> dict[str, Any]:
        opts: dict[str, Any] = dict(
            language=self.language,
            task="transcribe",
            beam_size=1,
            best_of=1,
            temperature=0.0 if duration_s <= LONG_CLIP_S else (0.0, 0.4, 0.8),
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            condition_on_previous_text=False,
            without_timestamps=duration_s <= SINGLE_WINDOW_S,
            initial_prompt=initial_prompt or None,
            vad_filter=duration_s > VAD_MIN_S,
        )
        if opts["vad_filter"]:
            opts["vad_parameters"] = {"min_silence_duration_ms": 500, "speech_pad_ms": 300}
        return opts

    def _run(self, audio: np.ndarray, opts: dict[str, Any]) -> tuple[str, float]:
        """Decode; returns (text, max no_speech_prob over segments)."""
        segments, _info = self._model.transcribe(audio, **opts)
        texts: list[str] = []
        no_speech = 0.0
        for seg in segments:
            texts.append(seg.text)
            no_speech = max(no_speech, float(getattr(seg, "no_speech_prob", 0.0) or 0.0))
        return " ".join(t.strip() for t in texts if t and t.strip()), no_speech

    def _run_segments(self, audio: np.ndarray, opts: dict[str, Any]) -> list[tuple[float, float, str, float]]:
        """Decode; returns [(start_s, end_s, text, no_speech_prob)]."""
        try:
            segments, _info = self._model.transcribe(audio, **opts)
            return [(float(getattr(s, "start", 0.0) or 0.0), float(getattr(s, "end", 0.0) or 0.0),
                     s.text, float(getattr(s, "no_speech_prob", 0.0) or 0.0)) for s in segments]
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            self._fallback_to_cpu(exc)
            segments, _info = self._model.transcribe(audio, **opts)
            return [(float(getattr(s, "start", 0.0) or 0.0), float(getattr(s, "end", 0.0) or 0.0),
                     s.text, float(getattr(s, "no_speech_prob", 0.0) or 0.0)) for s in segments]

    def _run_with_fallback(self, audio: np.ndarray, opts: dict[str, Any]) -> tuple[str, float]:
        try:
            return self._run(audio, opts)
        except RuntimeError as exc:
            # cuBLAS/cuDNN DLL problems often only show up at first inference.
            if self.device != "cuda":
                raise
            self._fallback_to_cpu(exc)
            return self._run(audio, opts)

    # -- public API -----------------------------------------------------------

    def transcribe(self, audio: np.ndarray, initial_prompt: str | None = None) -> str:
        t0 = time.perf_counter()
        a = _to_mono_float32(audio)
        duration = a.size / SAMPLE_RATE
        stats: dict[str, Any] = {"duration_s": duration, "skipped": None}
        self.last_stats = stats
        if duration < MIN_DURATION_S:
            stats["skipped"] = "too_short"
            log.debug("skip: clip %.2fs is too short", duration)
            return ""

        if a.size:
            a = a - np.float32(a.mean())  # remove DC offset before the energy gate
        info = analyze(a)
        stats.update(max_rms=info["max_rms"], voiced_s=info["voiced_s"])
        if info["silent"]:
            stats["skipped"] = "silent"
            log.debug("skip: silent (max rms %.4f, voiced %.2fs)", info["max_rms"], info["voiced_s"])
            return ""

        a = a[info["start"]:info["end"]]
        if a.size / SAMPLE_RATE < MIN_DURATION_S:  # pad tiny bursts so whisper gets context
            a = np.pad(a, (0, int(MIN_DURATION_S * SAMPLE_RATE) - a.size))
        a = normalize(a)
        trimmed = a.size / SAMPLE_RATE
        opts = self._options(trimmed, initial_prompt)
        stats.update(trimmed_s=trimmed, vad=opts["vad_filter"])

        with self._lock:
            text, no_speech = self._run_with_fallback(a, opts)

        text = clean_annotations(text)
        weak = info["max_rms"] < WEAK_SIGNAL_RMS or info["voiced_s"] < WEAK_VOICED_S
        if text and is_hallucination(text) and (weak or no_speech >= 0.5):
            log.debug("dropped likely hallucination %r (weak=%s, no_speech=%.2f)", text, weak, no_speech)
            stats["skipped"] = "hallucination"
            text = ""
        stats["latency_s"] = time.perf_counter() - t0
        log.debug("transcribed %.2fs (trimmed %.2fs) in %.3fs", duration, trimmed, stats["latency_s"])
        return text

    def transcribe_live(self, audio: np.ndarray, initial_prompt: str | None = None, *,
                        timestamps: bool = False) -> list[tuple[float, float, str]]:
        """Quick pass for live captions while the user is still speaking.

        Greedy, single temperature, no VAD; only *leading* silence is trimmed (the
        tail may be a word in progress). Returns ``[(start_s, end_s, text)]`` with
        times relative to the start of ``audio`` (real times only when
        ``timestamps`` is True). Same silence and hallucination guards as
        :meth:`transcribe`; doesn't touch :attr:`last_stats`. Keep clips under 30 s.
        """
        a = _to_mono_float32(audio)
        if a.size / SAMPLE_RATE < MIN_DURATION_S:
            return []
        a = a - np.float32(a.mean())
        info = analyze(a)
        if info["silent"]:
            return []
        lead = int(info["start"])
        a = normalize(a[lead:])
        if a.size / SAMPLE_RATE < MIN_DURATION_S:
            a = np.pad(a, (0, int(MIN_DURATION_S * SAMPLE_RATE) - a.size))
        opts = self._options(min(a.size / SAMPLE_RATE, SINGLE_WINDOW_S), initial_prompt)
        opts.update(temperature=0.0, vad_filter=False, without_timestamps=not timestamps)
        opts.pop("vad_parameters", None)
        with self._lock:
            raw = self._run_segments(a, opts)
        offset = lead / SAMPLE_RATE
        out = [(s + offset, e + offset, clean_annotations(t.strip())) for s, e, t, _ns in raw]
        out = [seg for seg in out if seg[2]]
        text = " ".join(seg[2] for seg in out)
        no_speech = max((ns for *_, ns in raw), default=0.0)
        weak = info["max_rms"] < WEAK_SIGNAL_RMS or info["voiced_s"] < WEAK_VOICED_S
        if text and is_hallucination(text) and (weak or no_speech >= 0.5):
            return []
        return out

    def warmup(self) -> None:
        """Run one tiny inference so the first real dictation is not slow."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(SAMPLE_RATE) * 0.01).astype(np.float32)
        with self._lock:
            try:
                self._run_with_fallback(noise, self._options(1.0, None))
            except Exception:
                log.exception("warmup inference failed")
                return
        try:  # Silero VAD (used for long clips) loads lazily; load it now too
            from faster_whisper.vad import get_vad_model
            get_vad_model()
        except Exception:
            log.debug("VAD warmup skipped", exc_info=True)
        log.info("warmup done in %.2fs", time.perf_counter() - t0)
