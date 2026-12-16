"""AudioRecorder tests: no microphone needed (sounddevice is faked)."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import pytest
import sounddevice as sd

from speakkkk import recorder as rec
from speakkkk.recorder import AudioRecorder, RecorderError, level_from_rms, resample

HOSTAPIS = [
    {"name": "MME"},
    {"name": "Windows DirectSound"},
    {"name": "Windows WASAPI"},
]
DEVICES = [
    {"name": "Microsoft Sound Mapper - Input", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
    {"name": "Microphone (USB Headset Pro Wi", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 44100.0},
    {"name": "Speakers (Realtek)", "hostapi": 0, "max_input_channels": 0, "default_samplerate": 44100.0},
    {"name": "Primary Sound Capture Driver", "hostapi": 1, "max_input_channels": 2, "default_samplerate": 44100.0},
    {"name": "Microphone (USB Headset Pro Wireless)", "hostapi": 1, "max_input_channels": 1, "default_samplerate": 44100.0},
    {"name": "Microphone (USB Headset Pro Wireless)", "hostapi": 2, "max_input_channels": 2, "default_samplerate": 48000.0},
    {"name": "Microphone Array (Realtek)", "hostapi": 2, "max_input_channels": 2, "default_samplerate": 48000.0},
    {"name": "Microphone Array (Realtek)", "hostapi": 2, "max_input_channels": 2, "default_samplerate": 48000.0},
]
WASAPI_HEADSET = 5


class FakeStream:
    """Stand-in for sd.InputStream; tests push blocks through the callback."""

    instances: list["FakeStream"] = []
    refuse: callable = staticmethod(lambda kw: None)   # return an exception to raise in __init__
    start_error: Exception | None = None
    stop_error: Exception | None = None

    def __init__(self, **kw):
        exc = FakeStream.refuse(kw)
        if exc is not None:
            raise exc
        self.kw = kw
        self.callback = kw["callback"]
        self.started = self.stopped = self.closed = self.aborted = False
        FakeStream.instances.append(self)

    def start(self):
        if FakeStream.start_error:
            raise FakeStream.start_error
        self.started = True

    def stop(self):
        if FakeStream.stop_error:
            raise FakeStream.stop_error
        self.stopped = True

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True

    def feed(self, block: np.ndarray, status=None) -> None:
        block = np.asarray(block, dtype=np.float32)
        if block.ndim == 1:
            block = block[:, None]
        self.callback(block, block.shape[0], None, status)

    def feed_signal(self, signal: np.ndarray, block: int | None = None) -> None:
        block = block or self.kw["blocksize"]
        for i in range(0, len(signal), block):
            self.feed(signal[i:i + block])


def fake_query_devices(device=None, kind=None):
    if device is None and kind is None:
        return [dict(d) for d in DEVICES]
    if device is None:
        return dict(DEVICES[0])
    return dict(DEVICES[device])


@pytest.fixture(autouse=True)
def fake_sd(monkeypatch):
    FakeStream.instances = []
    FakeStream.refuse = staticmethod(lambda kw: None)
    FakeStream.start_error = None
    FakeStream.stop_error = None
    monkeypatch.setattr(sd, "InputStream", FakeStream)
    monkeypatch.setattr(sd, "query_devices", fake_query_devices)
    monkeypatch.setattr(sd, "query_hostapis", lambda: [dict(h) for h in HOSTAPIS])
    yield


def sine(freq: float, seconds: float, rate: int, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ── level mapping ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rms, expected", [
    (1.0, 1.0), (2.0, 1.0), (10 ** (-30 / 20), 0.5), (0.001, 0.0), (1e-6, 0.0), (0.0, 0.0),
    (float("nan"), 0.0), (float("inf"), 0.0),
])
def test_level_from_rms(rms, expected):
    assert level_from_rms(rms) == pytest.approx(expected, abs=1e-6)


def test_level_callback_rate_range_and_smoothing():
    levels: list[float] = []
    r = AudioRecorder(on_level=levels.append)
    r.start()
    s = FakeStream.instances[-1]
    s.feed_signal(sine(440, 1.0, 16000, amp=0.5))
    n_loud = len(levels)
    assert 28 <= n_loud <= 32                     # ~30 Hz
    assert all(0.0 <= x <= 1.0 for x in levels)
    target = level_from_rms(0.5 / np.sqrt(2))
    assert levels[-1] == pytest.approx(target, abs=0.02)   # converged
    assert levels[0] < levels[-1]                           # attack is smoothed, not a jump

    s.feed_signal(np.zeros(int(0.1 * 16000), dtype=np.float32))
    after = levels[n_loud:]
    assert after and 0.0 < after[0] < levels[n_loud - 1]   # release decays gradually
    assert after == sorted(after, reverse=True)
    r.cancel()


def test_level_callback_exception_does_not_kill_stream(caplog):
    calls = []

    def bad(level):
        calls.append(level)
        raise RuntimeError("boom")

    r = AudioRecorder(on_level=bad)
    r.start()
    with caplog.at_level(logging.ERROR, logger="speakkkk.recorder"):
        FakeStream.instances[-1].feed_signal(sine(440, 0.5, 16000))
    audio = r.stop()
    assert len(calls) >= 10                       # kept being called
    assert audio.size == 8000                     # kept capturing
    assert sum("on_level" in rec_.message for rec_ in caplog.records) == 1  # logged once


# ── capture ──────────────────────────────────────────────────────────────────

def test_start_stop_returns_float32_mono():
    r = AudioRecorder()
    r.start()
    s = FakeStream.instances[-1]
    assert s.started and s.kw["samplerate"] == 16000 and s.kw["channels"] == 1
    assert s.kw["device"] == 0                    # default = MME Sound Mapper, resolved at init
    assert r.is_recording
    sig = sine(300, 1.0, 16000)
    s.feed_signal(sig)
    audio = r.stop()
    assert not r.is_recording
    assert s.stopped and s.closed
    assert audio.dtype == np.float32 and audio.ndim == 1
    np.testing.assert_array_equal(audio, sig)


def test_stop_without_audio_is_empty():
    r = AudioRecorder()
    empty = r.stop()                              # never started
    assert empty.dtype == np.float32 and empty.shape == (0,)
    r.start()
    audio = r.stop()
    assert audio.dtype == np.float32 and audio.shape == (0,)


def test_cancel_discards():
    r = AudioRecorder()
    r.start()
    FakeStream.instances[-1].feed_signal(sine(300, 0.5, 16000))
    r.cancel()
    assert not r.is_recording
    assert FakeStream.instances[-1].closed
    assert r.stop().size == 0


def test_start_is_idempotent_and_restartable():
    r = AudioRecorder()
    r.start()
    r.start()
    assert len(FakeStream.instances) == 1
    first = FakeStream.instances[-1]
    r.stop()
    r.start()
    second = FakeStream.instances[-1]
    first.feed(np.ones(320))                      # stale callback from old stream: ignored
    second.feed(np.full(320, 0.25))
    audio = r.stop()
    np.testing.assert_allclose(audio, 0.25)


def test_elapsed_runs_then_freezes():
    r = AudioRecorder()
    assert r.elapsed == 0.0
    r.start()
    time.sleep(0.05)
    assert r.elapsed >= 0.04
    r.stop()
    frozen = r.elapsed
    time.sleep(0.03)
    assert r.elapsed == frozen


def test_status_overflow_is_tolerated(caplog):
    r = AudioRecorder()
    r.start()
    with caplog.at_level(logging.DEBUG, logger="speakkkk.recorder"):
        FakeStream.instances[-1].feed(np.ones(320), status=sd.CallbackFlags(2))  # input overflow
    assert r.stop().size == 320
    assert any("status" in m.message for m in caplog.records)


def test_device_vanishing_returns_captured_audio():
    r = AudioRecorder()
    r.start()
    s = FakeStream.instances[-1]
    s.feed_signal(sine(300, 0.25, 16000))
    FakeStream.stop_error = sd.PortAudioError("Unanticipated host error", -9999)
    audio = r.stop()
    assert audio.size == 4000
    assert s.aborted and s.closed
    assert not r.is_recording


# ── resampling / formats ─────────────────────────────────────────────────────

def test_native_rate_fallback_resamples_to_16k():
    def refuse(kw):
        if kw["samplerate"] != 48000:
            return sd.PortAudioError("Error opening InputStream: Invalid sample rate", -9997)
    FakeStream.refuse = staticmethod(refuse)
    r = AudioRecorder(device="Microphone (USB Headset Pro Wireless)")
    r.start()
    s = FakeStream.instances[-1]
    assert s.kw["device"] == WASAPI_HEADSET and s.kw["samplerate"] == 48000
    s.feed_signal(sine(440, 1.0, 48000))
    audio = r.stop()
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert audio.size == 16000
    expected = sine(440, 1.0, 16000)
    np.testing.assert_allclose(audio[200:-200], expected[200:-200], atol=0.02)


def test_channel_fallback_downmixes():
    def refuse(kw):
        if kw["channels"] == 1:
            return sd.PortAudioError("Invalid number of channels", -9998)
    FakeStream.refuse = staticmethod(refuse)
    r = AudioRecorder()
    r.start()
    s = FakeStream.instances[-1]
    assert s.kw["channels"] == 2
    block = np.stack([np.full(320, 0.2), np.full(320, 0.4)], axis=1)
    s.feed(block)
    audio = r.stop()
    assert audio.ndim == 1 and audio.size == 320
    np.testing.assert_allclose(audio, 0.3, atol=1e-6)


@pytest.mark.parametrize("src, dst, n", [(48000, 16000, 48000), (44100, 16000, 44100),
                                         (8000, 16000, 8000), (16000, 16000, 1234),
                                         (48000, 16000, 7), (22050, 16000, 0)])
def test_resample_length_and_dtype(src, dst, n):
    x = np.random.default_rng(0).standard_normal(n).astype(np.float32) * 0.1
    y = resample(x, src, dst)
    assert y.dtype == np.float32 and y.ndim == 1
    assert y.size == round(n * dst / src)


@pytest.mark.parametrize("src", [48000, 44100])
def test_resample_preserves_speech_band_and_rejects_aliases(src):
    y = resample(sine(1000, 1.0, src), src, 16000)
    rms = float(np.sqrt(np.mean(y[500:-500] ** 2)))
    assert rms == pytest.approx(0.5 / np.sqrt(2), rel=0.05)
    alias = resample(sine(14000, 1.0, src), src, 16000)   # would fold to 2 kHz
    assert float(np.max(np.abs(alias[500:-500]))) < 0.02


# ── max_seconds ──────────────────────────────────────────────────────────────

def test_max_seconds_fires_once_and_caps_audio():
    fired = []
    r = AudioRecorder(max_seconds=0.1, on_max_reached=lambda: fired.append(threading.current_thread()))
    r.start()
    FakeStream.instances[-1].feed_signal(sine(300, 0.5, 16000))   # longer than the cap
    deadline = time.monotonic() + 2
    while not fired and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.15)
    assert len(fired) == 1
    assert fired[0] is not threading.main_thread()
    assert r.is_recording                          # caller decides what to do
    audio = r.stop()
    assert audio.size == 1600


def test_max_seconds_callback_may_stop_recorder():
    done = threading.Event()
    result = {}
    r = AudioRecorder(max_seconds=0.05)

    def on_max():
        result["audio"] = r.stop()
        done.set()

    r.on_max_reached = on_max
    r.start()
    FakeStream.instances[-1].feed(np.ones(320))
    assert done.wait(2), "on_max_reached deadlocked or never fired"
    assert not r.is_recording and result["audio"].size == 320


def test_max_seconds_not_fired_after_stop():
    fired = []
    r = AudioRecorder(max_seconds=0.05, on_max_reached=lambda: fired.append(1))
    r.start()
    r.stop()
    time.sleep(0.12)
    assert fired == []


# ── errors ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("exc, message", [
    (sd.PortAudioError("Error querying device -1", -1), rec.MSG_NO_MIC),
    (sd.PortAudioError("Invalid device", -9996), rec.MSG_NO_MIC),
    (sd.PortAudioError("Device unavailable", -9985), rec.MSG_BLOCKED),
    (sd.PortAudioError("Unanticipated host error", -9999), rec.MSG_BLOCKED),
])
def test_open_errors_map_to_friendly_messages(exc, message):
    FakeStream.refuse = staticmethod(lambda kw: exc)
    r = AudioRecorder()
    with pytest.raises(RecorderError) as info:
        r.start()
    assert str(info.value) == message
    assert not r.is_recording


def test_unknown_error_message_is_readable():
    FakeStream.refuse = staticmethod(lambda kw: RuntimeError("weird"))
    with pytest.raises(RecorderError, match="Couldn't open the microphone"):
        AudioRecorder().start()


def test_stream_start_failure_raises_and_cleans_up():
    FakeStream.start_error = sd.PortAudioError("Device unavailable", -9985)
    r = AudioRecorder()
    with pytest.raises(RecorderError, match="Microphone is in use"):
        r.start()
    assert not r.is_recording and FakeStream.instances[-1].closed
    assert r.stop().size == 0


def test_missing_portaudio(monkeypatch):
    monkeypatch.setattr(rec, "sd", None)
    with pytest.raises(RecorderError):
        AudioRecorder().start()
    assert AudioRecorder.list_input_devices() == []


# ── devices ──────────────────────────────────────────────────────────────────

def test_list_input_devices_prefers_wasapi_and_dedupes():
    assert AudioRecorder.list_input_devices() == [
        "Microphone (USB Headset Pro Wireless)",
        "Microphone Array (Realtek)",
    ]


def test_list_input_devices_falls_back_without_wasapi(monkeypatch):
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "MME"}, {"name": "Windows DirectSound"}, {"name": "Other"}])
    names = AudioRecorder.list_input_devices()
    assert names == ["Microphone (USB Headset Pro Wi"]


def test_device_resolution_by_name():
    assert rec._resolve_device("Microphone (USB Headset Pro Wireless)") == WASAPI_HEADSET
    assert rec._resolve_device("microphone array (realtek)") == 6
    assert rec._resolve_device("USB Headset") == WASAPI_HEADSET
    assert rec._resolve_device("Nonexistent") is None


def test_set_device_and_unknown_device_falls_back_to_default():
    r = AudioRecorder()
    r.set_device("Microphone Array (Realtek)")
    r.start()
    assert FakeStream.instances[-1].kw["device"] == 6
    r.stop()
    r.set_device("Gone Mic")
    r.start()
    assert FakeStream.instances[-1].kw["device"] == 0
    r.stop()
    r.set_device(None)
    assert r.device is None
