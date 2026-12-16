"""Live captions: the re-transcription loop, recorder snapshots and the live transcriber pass."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from speakkkk import live as live_mod
from speakkkk.live import LiveCaptioner

SR = 16000


class GrowingAudio:
    """Stands in for AudioRecorder.snapshot: audio grows as time passes."""

    def __init__(self, seconds_per_call: float = 0.25, total: float = 3.0) -> None:
        self.t = 0.0
        self.step = seconds_per_call
        self.total = total

    def __call__(self, since: float):
        self.t = min(self.total, self.t + self.step)
        start = min(since, self.t)
        return np.ones(int((self.t - start) * SR), dtype=np.float32) * 0.1, start


class WordsTranscriber:
    """One word per half second of audio; records what it was given."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, str | None, bool]] = []

    def transcribe_live(self, audio, initial_prompt=None, *, timestamps=False):
        dur = audio.size / SR
        self.calls.append((dur, initial_prompt, timestamps))
        n = int(dur / 0.5)
        return [(i * 0.5, (i + 1) * 0.5, f"w{i}") for i in range(n)]


def run_until(cond, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline and not cond():
        time.sleep(0.01)
    return cond()


def test_captions_grow_while_recording():
    captions: list[str] = []
    t = WordsTranscriber()
    lc = LiveCaptioner(lambda: t, GrowingAudio(), captions.append)
    lc.start()
    assert run_until(lambda: captions and captions[-1].count("w") >= 6)
    lc.stop(timeout=1)
    assert captions[0] != captions[-1]
    assert captions == sorted(captions, key=len)          # only grows here
    assert len(captions) == len(set(captions))            # unchanged text isn't re-sent


def test_no_caption_after_stop():
    captions: list[str] = []
    t = WordsTranscriber()
    lc = LiveCaptioner(lambda: t, GrowingAudio(total=60), captions.append)
    lc.start()
    assert run_until(lambda: len(captions) >= 2)
    lc.stop(timeout=1)
    n = len(captions)
    time.sleep(0.15)
    assert len(captions) == n
    assert not lc.running


def test_waits_for_model_then_runs():
    captions: list[str] = []
    holder: dict = {"t": None}
    lc = LiveCaptioner(lambda: holder["t"], GrowingAudio(), captions.append)
    lc.start()
    time.sleep(0.15)
    assert captions == []
    holder["t"] = WordsTranscriber()
    assert run_until(lambda: captions)
    lc.stop(timeout=1)


def test_long_dictation_commits_and_keeps_window_short(monkeypatch):
    monkeypatch.setattr(live_mod, "COMMIT_AFTER_S", 2.0)
    captions: list[str] = []
    t = WordsTranscriber()
    snap = GrowingAudio(seconds_per_call=0.4, total=10.0)
    lc = LiveCaptioner(lambda: t, snap, captions.append, base_prompt="Vocabulary: Kubernetes.")
    lc.start()
    assert run_until(lambda: snap.t >= 10.0 and captions and captions[-1].count("w") >= 15, timeout=5)
    lc.stop(timeout=1)
    assert max(d for d, _p, _ts in t.calls) <= 2.0 + 0.4 + 1e-6   # window never grows unbounded
    assert any(ts for _d, _p, ts in t.calls)                     # timestamps asked when committing
    later = [p for _d, p, _ts in t.calls if p and "w" in p]
    assert later and all(p.startswith("Vocabulary: Kubernetes.") for p in later)  # context carried over


def test_process_is_applied_and_errors_dont_kill_the_loop():
    captions: list[str] = []
    state = {"n": 0}

    class Flaky(WordsTranscriber):
        def transcribe_live(self, audio, initial_prompt=None, *, timestamps=False):
            state["n"] += 1
            if state["n"] == 2:
                raise RuntimeError("boom")
            return super().transcribe_live(audio, initial_prompt, timestamps=timestamps)

    t = Flaky()
    lc = LiveCaptioner(lambda: t, GrowingAudio(), captions.append, process=str.upper)
    lc.start()
    assert run_until(lambda: captions and captions[-1].count("W") >= 4)
    lc.stop(timeout=1)
    assert all(c == c.upper() for c in captions)


def test_callback_exception_is_contained():
    def bad(_text):
        raise ValueError("overlay gone")

    t = WordsTranscriber()
    lc = LiveCaptioner(lambda: t, GrowingAudio(), bad)
    lc.start()
    assert run_until(lambda: lc.passes >= 3)
    lc.stop(timeout=1)


# ── recorder.snapshot ────────────────────────────────────────────────────────


def test_recorder_snapshot_tail_and_offset():
    from speakkkk.recorder import AudioRecorder

    rec = AudioRecorder.__new__(AudioRecorder)
    rec.sample_rate = SR
    rec._stream_rate = SR
    rec._chunks = [np.full(1600, i, dtype=np.float32) for i in range(10)]   # 10 × 0.1 s
    audio, start = rec.snapshot()
    assert audio.size == 16000 and start == 0.0
    audio, start = rec.snapshot(0.55)
    assert start == pytest.approx(0.5)            # rounded down to a block boundary
    assert audio.size == 8000 and audio[0] == 5
    audio, start = rec.snapshot(5.0)
    assert audio.size == 0 and start == pytest.approx(1.0)


def test_recorder_snapshot_resamples():
    from speakkkk.recorder import AudioRecorder

    rec = AudioRecorder.__new__(AudioRecorder)
    rec.sample_rate = SR
    rec._stream_rate = 48000
    rec._chunks = [np.zeros(4800, dtype=np.float32) for _ in range(10)]
    audio, start = rec.snapshot(0.5)
    assert start == pytest.approx(0.5)
    assert abs(audio.size - 8000) <= 2 and audio.dtype == np.float32


def test_recorder_snapshot_empty():
    from speakkkk.recorder import AudioRecorder

    rec = AudioRecorder.__new__(AudioRecorder)
    rec.sample_rate = SR
    rec._stream_rate = SR
    rec._chunks = []
    audio, start = rec.snapshot()
    assert audio.size == 0 and start == 0.0


# ── Transcriber.transcribe_live ──────────────────────────────────────────────


class _Seg:
    def __init__(self, start, end, text, no_speech=0.0):
        self.start, self.end, self.text, self.no_speech_prob = start, end, text, no_speech


class _FakeModel:
    def __init__(self, segs):
        self.segs = segs
        self.opts = None

    def transcribe(self, audio, **opts):
        self.opts = opts
        return iter(self.segs), None


def _live_transcriber(segs):
    from speakkkk.transcriber import Transcriber

    t = Transcriber.__new__(Transcriber)
    t._lock = threading.RLock()
    t._model = _FakeModel(segs)
    t.device, t.compute_type, t.model_size, t.language = "cpu", "int8", "tiny.en", "en"
    t.last_stats = {"untouched": True}
    return t


def _speechy(seconds: float, lead_silence: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(1)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    voice = (0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    voice += rng.standard_normal(n).astype(np.float32) * 0.01
    return np.concatenate([np.zeros(int(lead_silence * SR), np.float32), voice])


def test_transcribe_live_fast_options_and_offsets():
    t = _live_transcriber([_Seg(0.0, 1.0, " Hello there."), _Seg(1.0, 2.0, " General")])
    segs = t.transcribe_live(_speechy(2.0, lead_silence=1.0), "Vocabulary: X.", timestamps=True)
    opts = t._model.opts
    assert opts["temperature"] == 0.0 and opts["vad_filter"] is False and opts["beam_size"] == 1
    assert opts["without_timestamps"] is False and opts["initial_prompt"] == "Vocabulary: X."
    assert [s[2] for s in segs] == ["Hello there.", "General"]
    assert 0.5 < segs[0][0] < 1.0                  # shifted back by the trimmed leading silence
    assert t.last_stats == {"untouched": True}


def test_transcribe_live_skips_silence_and_short():
    t = _live_transcriber([_Seg(0, 1, " Thank you.")])
    assert t.transcribe_live(np.zeros(SR, np.float32)) == []
    assert t.transcribe_live(_speechy(0.1)) == []
    assert t._model.opts is None                    # model never called


def test_transcribe_live_drops_hallucination_on_no_speech():
    t = _live_transcriber([_Seg(0, 1, " Thank you.", no_speech=0.9)])
    assert t.transcribe_live(_speechy(1.5)) == []
