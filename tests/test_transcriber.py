"""Transcriber tests with a fake WhisperModel: no network, model or GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

import speakkkk.transcriber as tr

SR = 16000


class FakeModel:
    instances: list["FakeModel"] = []
    fail_on: set[str] = set()          # devices whose load raises
    fail_infer_on: set[str] = set()    # devices whose inference raises
    reply = "Hello world."
    no_speech = 0.05
    multilingual = False

    def __init__(self, path, device="auto", compute_type="default", cpu_threads=0, num_workers=1, **kw):
        if device in FakeModel.fail_on:
            raise RuntimeError(f"cannot load on {device}")
        self.path, self.device, self.compute_type = path, device, compute_type
        self.cpu_threads, self.num_workers = cpu_threads, num_workers
        self.calls: list[tuple[np.ndarray, dict]] = []
        self.model = SimpleNamespace(is_multilingual=FakeModel.multilingual)
        FakeModel.instances.append(self)

    def transcribe(self, audio, **opts):
        if self.device in FakeModel.fail_infer_on:
            raise RuntimeError("cublas64_12.dll not found")
        self.calls.append((audio, opts))
        segs = [SimpleNamespace(text=" " + FakeModel.reply, no_speech_prob=FakeModel.no_speech)]
        return iter(segs), SimpleNamespace(language="en")


class FakeCT2:
    def __init__(self, cuda=0, cuda_types=("float16", "int8_float16", "int8", "float32")):
        self.cuda, self.cuda_types = cuda, set(cuda_types)

    def get_cuda_device_count(self):
        return self.cuda

    def get_supported_compute_types(self, device):
        return self.cuda_types if device == "cuda" else {"int8", "int8_float32", "float32"}


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    FakeModel.instances = []
    FakeModel.fail_on, FakeModel.fail_infer_on = set(), set()
    FakeModel.reply, FakeModel.no_speech, FakeModel.multilingual = "Hello world.", 0.05, False
    monkeypatch.setattr(tr, "WhisperModel", FakeModel)
    monkeypatch.setattr(tr, "_resolve_model_path", lambda size, root=None: f"/models/{size}")
    monkeypatch.setattr(tr, "ctranslate2", FakeCT2(cuda=0))
    return monkeypatch


def speech(seconds=2.0, amp=0.3, lead=0.5, tail=0.5, noise=0.001):
    """A tone burst with silent lead and tail plus a low noise floor (a stand-in for speech)."""
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * SR)) / SR
    tone = amp * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    clip = np.concatenate([np.zeros(int(lead * SR)), tone, np.zeros(int(tail * SR))])
    return (clip + rng.standard_normal(clip.size) * noise).astype(np.float32)


def model(t: tr.Transcriber) -> FakeModel:
    return t._model


# ── device / compute type resolution ─────────────────────────────────────────

def test_auto_cpu_when_no_cuda():
    t = tr.Transcriber("tiny.en")
    assert (t.device, t.compute_type) == ("cpu", "int8")
    assert model(t).num_workers == 1


def test_auto_cuda_float16(fake):
    fake.setattr(tr, "ctranslate2", FakeCT2(cuda=1))
    t = tr.Transcriber("base.en")
    assert (t.device, t.compute_type) == ("cuda", "float16")
    assert model(t).device == "cuda"


def test_auto_cuda_int8_float16_when_no_fp16(fake):
    fake.setattr(tr, "ctranslate2", FakeCT2(cuda=1, cuda_types=("int8_float16", "int8", "float32")))
    t = tr.Transcriber("base.en")
    assert t.compute_type == "int8_float16"


def test_explicit_values_respected():
    t = tr.Transcriber("tiny.en", device="cpu", compute_type="float32", cpu_threads=3)
    assert (t.device, t.compute_type) == ("cpu", "float32")
    assert model(t).cpu_threads == 3


def test_cuda_load_failure_falls_back_to_cpu(fake):
    fake.setattr(tr, "ctranslate2", FakeCT2(cuda=1))
    FakeModel.fail_on = {"cuda"}
    t = tr.Transcriber("small.en")
    assert (t.device, t.compute_type) == ("cpu", "int8")
    assert model(t).device == "cpu"


def test_cpu_load_failure_raises():
    FakeModel.fail_on = {"cpu"}
    with pytest.raises(RuntimeError):
        tr.Transcriber("tiny.en", device="cpu")


def test_cuda_inference_failure_falls_back_to_cpu(fake):
    fake.setattr(tr, "ctranslate2", FakeCT2(cuda=1))
    FakeModel.fail_infer_on = {"cuda"}
    t = tr.Transcriber("tiny.en")
    assert t.device == "cuda"
    assert t.transcribe(speech()) == "Hello world."
    assert (t.device, t.compute_type) == ("cpu", "int8")


def test_cuda_count_exception_means_cpu(fake):
    class Broken(FakeCT2):
        def get_cuda_device_count(self):
            raise RuntimeError("driver")
    fake.setattr(tr, "ctranslate2", Broken())
    assert tr.resolve_device("auto") == "cpu"


@pytest.mark.parametrize("cores,expected", [(None, 1), (1, 1), (2, 1), (8, 4), (16, 8), (64, 8)])
def test_default_cpu_threads(fake, cores, expected):
    fake.setattr(tr.os, "cpu_count", lambda: cores)
    assert tr.default_cpu_threads() == expected


def test_cpu_threads_zero_uses_default(fake):
    fake.setattr(tr, "default_cpu_threads", lambda: 5)
    t = tr.Transcriber("tiny.en", cpu_threads=0)
    assert model(t).cpu_threads == 5 and t.cpu_threads == 5


# ── language handling ────────────────────────────────────────────────────────

@pytest.mark.parametrize("size,lang,multi,expected", [
    ("tiny.en", "auto", False, "en"),
    ("tiny.en", "fr", False, "en"),
    ("large-v3-turbo", "auto", True, None),
    ("large-v3-turbo", "fr", True, "fr"),
    ("large-v3-turbo", "", True, None),
    ("distil-large-v3", "en", True, "en"),
    ("some-english-only", "auto", False, "en"),  # model reports not multilingual
])
def test_language(size, lang, multi, expected):
    FakeModel.multilingual = multi
    t = tr.Transcriber(size, language=lang)
    t.transcribe(speech())
    assert model(t).calls[-1][1]["language"] == expected


# ── skipping / filtering ─────────────────────────────────────────────────────

def test_empty_and_too_short_skip_model():
    t = tr.Transcriber("tiny.en")
    assert t.transcribe(np.zeros(0, dtype=np.float32)) == ""
    assert t.transcribe(np.full(int(0.2 * SR), 0.3, dtype=np.float32)) == ""
    assert model(t).calls == []
    assert t.last_stats["skipped"] == "too_short"


def test_silence_skips_model():
    t = tr.Transcriber("tiny.en")
    rng = np.random.default_rng(1)
    assert t.transcribe((rng.standard_normal(3 * SR) * 0.001).astype(np.float32)) == ""
    assert t.transcribe(np.zeros(2 * SR, dtype=np.float32)) == ""
    assert model(t).calls == []
    assert t.last_stats["skipped"] == "silent"


@pytest.mark.parametrize("kind", ["white", "hum"])
def test_stationary_noise_skips_model(kind):
    t = tr.Transcriber("tiny.en")
    n = 3 * SR
    if kind == "white":
        audio = np.random.default_rng(2).standard_normal(n) * 0.02  # loud hiss, -34 dBFS
    else:
        audio = 0.05 * np.sin(2 * np.pi * 50 * np.arange(n) / SR)
    assert t.transcribe(audio.astype(np.float32)) == ""
    assert model(t).calls == []


def test_single_click_is_silence():
    t = tr.Transcriber("tiny.en")
    audio = np.zeros(2 * SR, dtype=np.float32)
    audio[SR:SR + 160] = 0.8  # 10 ms key click
    assert t.transcribe(audio) == ""
    assert model(t).calls == []


def test_speech_is_transcribed_and_trimmed():
    t = tr.Transcriber("tiny.en")
    assert t.transcribe(speech(seconds=2.0, lead=2.0, tail=2.0)) == "Hello world."
    audio, opts = model(t).calls[-1]
    # 2 s of tone plus about 0.3 s of padding on each side, not 6 s
    assert 2.3 <= audio.size / SR <= 2.8
    assert audio.dtype == np.float32


def test_fast_decode_options_short_clip():
    t = tr.Transcriber("tiny.en")
    t.transcribe(speech(), initial_prompt="Vocabulary: Kubernetes.")
    opts = model(t).calls[-1][1]
    assert opts["beam_size"] == 1 and opts["best_of"] == 1
    assert opts["temperature"] == 0.0
    assert opts["condition_on_previous_text"] is False
    assert opts["without_timestamps"] is True
    assert opts["vad_filter"] is False
    assert opts["initial_prompt"] == "Vocabulary: Kubernetes."


def test_long_clip_uses_vad_timestamps_and_fallback():
    t = tr.Transcriber("tiny.en")
    t.transcribe(speech(seconds=35.0))
    opts = model(t).calls[-1][1]
    assert opts["vad_filter"] is True
    assert opts["without_timestamps"] is False
    assert isinstance(opts["temperature"], tuple) and opts["temperature"][0] == 0.0


def test_empty_prompt_becomes_none():
    t = tr.Transcriber("tiny.en")
    t.transcribe(speech(), initial_prompt="")
    assert model(t).calls[-1][1]["initial_prompt"] is None


def test_quiet_audio_is_normalized():
    t = tr.Transcriber("tiny.en")
    t.transcribe(speech(amp=0.05, noise=0.0002))
    audio = model(t).calls[-1][0]
    assert abs(float(np.max(np.abs(audio))) - tr.TARGET_PEAK) < 0.02


def test_normalization_gain_is_capped():
    t = tr.Transcriber("tiny.en")
    t.transcribe(speech(amp=0.005, noise=0.00005))
    audio = model(t).calls[-1][0]
    assert float(np.max(np.abs(audio))) <= 0.005 * 1.05 * tr.MAX_GAIN


def test_loud_audio_not_rescaled():
    t = tr.Transcriber("tiny.en")
    t.transcribe(speech(amp=0.6))
    audio = model(t).calls[-1][0]
    assert 0.55 < float(np.max(np.abs(audio))) <= 0.62


def test_int16_and_stereo_input():
    t = tr.Transcriber("tiny.en")
    mono = speech()
    stereo = np.stack([mono, mono], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    assert t.transcribe(pcm) == "Hello world."
    assert model(t).calls[-1][0].ndim == 1


@pytest.mark.parametrize("reply", ["Thank you.", "you", "Thanks for watching!", " thank you very much "])
def test_hallucination_dropped_on_weak_signal(reply):
    FakeModel.reply = reply
    t = tr.Transcriber("tiny.en")
    # faint (below -40 dBFS) but not silent
    assert t.transcribe(speech(amp=0.012, noise=0.0002)) == ""
    assert t.last_stats["skipped"] == "hallucination"


def test_hallucination_dropped_when_model_says_no_speech():
    FakeModel.reply, FakeModel.no_speech = "Thank you.", 0.8
    t = tr.Transcriber("tiny.en")
    assert t.transcribe(speech(amp=0.3)) == ""


def test_real_thank_you_kept_on_strong_signal():
    FakeModel.reply, FakeModel.no_speech = "Thank you.", 0.02
    t = tr.Transcriber("tiny.en")
    assert t.transcribe(speech(amp=0.3, seconds=1.0)) == "Thank you."


def test_non_hallucination_kept_on_weak_signal():
    FakeModel.reply = "Turn on the lights."
    t = tr.Transcriber("tiny.en")
    assert t.transcribe(speech(amp=0.012, noise=0.0002)) == "Turn on the lights."


@pytest.mark.parametrize("reply,expected", [
    ("[BLANK_AUDIO]", ""),
    ("(music)", ""),
    ("\u266a\u266a", ""),
    ("Hello [Music] world.", "Hello world."),
])
def test_annotations_removed(reply, expected):
    FakeModel.reply = reply
    t = tr.Transcriber("tiny.en")
    assert t.transcribe(speech()) == expected


# ── warmup / threading ───────────────────────────────────────────────────────

def test_warmup_runs_one_inference():
    t = tr.Transcriber("tiny.en")
    t.warmup()
    calls = model(t).calls
    assert len(calls) == 1
    assert calls[0][1]["beam_size"] == 1


def test_warmup_never_raises(fake):
    t = tr.Transcriber("tiny.en")

    def boom(*a, **k):
        raise ValueError("x")
    fake.setattr(model(t), "transcribe", boom)
    t.warmup()  # logged, not raised


def test_concurrent_transcribe_is_serialized():
    import threading
    import time

    active, peak = [0], [0]

    class Slow(FakeModel):
        def transcribe(self, audio, **opts):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            active[0] -= 1
            return super().transcribe(audio, **opts)

    tr.WhisperModel = Slow  # restored by the monkeypatch fixture
    t = tr.Transcriber("tiny.en")
    threads = [threading.Thread(target=t.transcribe, args=(speech(),)) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert peak[0] == 1
    assert len(model(t).calls) == 4


def test_is_english_only():
    assert tr.is_english_only("tiny.en")
    assert tr.is_english_only(r"C:\models\base.en\\")
    assert not tr.is_english_only("large-v3")


def test_redaction_blocks_are_removed():
    from speakkkk.transcriber import clean_annotations

    assert clean_annotations("for an \u2588\u2588\u2588\u2588\u2588\u2588.") == "for an."
    assert clean_annotations("\u2588\u2588") == ""
