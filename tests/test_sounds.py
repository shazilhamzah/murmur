"""sounds.py tests: WAV generation and fault-tolerant playback (no audio output)."""

from __future__ import annotations

import wave

import numpy as np
import pytest

from speakkkk import sounds


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEAKKKK_HOME", str(tmp_path))
    monkeypatch.setattr(sounds, "_ready_dir", None)
    sounds.set_enabled(True)
    yield tmp_path
    sounds.set_enabled(True)


class Recorder:
    def __init__(self, exc: Exception | None = None):
        self.calls: list[tuple[str, int]] = []
        self.exc = exc

    def __call__(self, path, flags):
        self.calls.append((path, flags))
        if self.exc:
            raise self.exc


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        params = w.getparams()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return params, data


@pytest.mark.parametrize("name", sounds.SOUND_NAMES)
def test_wav_files_are_valid_short_and_soft(name, isolated_home):
    sounds.prepare()
    path = isolated_home / "cache" / "sounds" / f"{name}.wav"
    assert path.exists()
    params, data = read_wav(path)
    assert params.nchannels == 1 and params.sampwidth == 2 and params.framerate == sounds.SAMPLE_RATE
    duration = params.nframes / params.framerate
    assert 0.05 <= duration <= 0.25
    peak = np.abs(data.astype(np.int32)).max() / 32768.0
    assert peak < 0.99                                   # no clipping
    peak_db = 20 * np.log10(peak)
    assert -24.0 <= peak_db <= -14.0                     # quiet UI level (~-18 dBFS)
    # Edges faded: no click at the start or end.
    assert abs(int(data[0])) < 50 and abs(int(data[-1])) < 50


def test_sounds_are_distinct():
    waves = {n: sounds.synthesize(n) for n in sounds.SOUND_NAMES}
    assert len({w.size for w in waves.values()} | {round(float(w[:200].sum()), 6) for w in waves.values()}) > 1
    for name, w in waves.items():
        assert np.isfinite(w).all(), name


def test_start_rises_and_stop_falls():
    def dominant(x):
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        return np.fft.rfftfreq(x.size, 1 / sounds.SAMPLE_RATE)[spec.argmax()]

    for name, rising in (("start", True), ("stop", False)):
        w = sounds.synthesize(name)
        n = int(0.05 * sounds.SAMPLE_RATE)
        first, last = dominant(w[:n]), dominant(w[-3 * n:])
        assert (last > first) == rising, (name, first, last)


def test_unknown_sound_name_rejected_by_synth():
    with pytest.raises(ValueError):
        sounds.synthesize("nope")


def test_regenerates_when_missing_or_version_bumped(isolated_home, monkeypatch):
    sounds.prepare()
    directory = isolated_home / "cache" / "sounds"
    (directory / "done.wav").unlink()
    sounds.prepare()
    assert (directory / "done.wav").exists()

    stamp = (directory / "start.wav").stat().st_mtime_ns
    (directory / "start.wav").write_bytes(b"junk")
    monkeypatch.setattr(sounds, "SOUNDS_VERSION", sounds.SOUNDS_VERSION + 1)
    monkeypatch.setattr(sounds, "_ready_dir", None)
    sounds.prepare()
    assert (directory / "VERSION").read_text().strip() == str(sounds.SOUNDS_VERSION)
    params, _ = read_wav(directory / "start.wav")
    assert params.nframes > 0
    assert (directory / "start.wav").stat().st_mtime_ns >= stamp


def test_play_uses_async_filename_flags(monkeypatch):
    fake = Recorder()
    monkeypatch.setattr(sounds.winsound, "PlaySound", fake)
    sounds.play("start")
    assert len(fake.calls) == 1
    path, flags = fake.calls[0]
    assert path.endswith("start.wav")
    w = sounds.winsound
    assert flags == w.SND_FILENAME | w.SND_ASYNC | w.SND_NODEFAULT


def test_play_never_raises(monkeypatch, caplog):
    monkeypatch.setattr(sounds.winsound, "PlaySound", Recorder(RuntimeError("driver exploded")))
    for name in sounds.SOUND_NAMES:
        sounds.play(name)                                 # must not raise
    sounds.play("bogus")                                  # unknown name: logged, no raise
    assert any("could not play" in r.message for r in caplog.records)


def test_play_never_raises_when_generation_fails(monkeypatch):
    def broken(_name):
        raise OSError("disk full")
    monkeypatch.setattr(sounds, "synthesize", broken)
    monkeypatch.setattr(sounds.winsound, "PlaySound", Recorder())
    sounds.play("done")
    sounds.prepare()


def test_set_enabled_mutes(monkeypatch):
    fake = Recorder()
    monkeypatch.setattr(sounds.winsound, "PlaySound", fake)
    sounds.set_enabled(False)
    assert not sounds.is_enabled()
    sounds.play("done")
    assert fake.calls == []
    sounds.set_enabled(True)
    sounds.play("done")
    assert len(fake.calls) == 1
