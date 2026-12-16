import sys
import threading
import time

import numpy as np
import pytest
from PIL import Image

from speakkkk import overlay as ov
from speakkkk.overlay import Overlay, OverlayAnimator, PillRenderer, premultiply, unpremultiply, frame_to_image

DT = 1 / 60


# ── pixels ───────────────────────────────────────────────────────────────────

def test_premultiply_known_values():
    img = Image.new("RGBA", (2, 1))
    img.putpixel((0, 0), (200, 100, 50, 128))
    img.putpixel((1, 0), (255, 255, 255, 0))
    out = premultiply(img)
    assert out.dtype == np.uint8 and out.shape == (1, 2, 4)
    b, g, r, a = out[0, 0]
    assert a == 128
    assert (r, g, b) == (round(200 * 128 / 255), round(100 * 128 / 255), round(50 * 128 / 255))
    assert tuple(out[0, 1]) == (0, 0, 0, 0)                      # fully transparent → zero color


def test_premultiply_roundtrip_and_invariant():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
    arr[..., 3] = np.maximum(arr[..., 3], 1)
    pm = premultiply(Image.fromarray(arr, "RGBA"))
    assert (pm[..., :3] <= pm[..., 3:4]).all()                   # premultiplied invariant
    back = unpremultiply(pm)
    opaque = arr[..., 3] > 200
    assert np.abs(back[opaque].astype(int) - arr[opaque].astype(int)).max() <= 2


# ── renderer ─────────────────────────────────────────────────────────────────

def _scene(mode="dark", scale=1.0, setup=None, run=0.5):
    anim = OverlayAnimator(PillRenderer(mode, scale))
    t = 0.0
    setup(anim, t)
    while t < run:
        t += DT
        anim.feed_levels([0.6])
        anim.tick(t)
    return anim, t


STATES = {
    "recording": lambda a, t: a.show_recording(t, "ctrl+alt+space"),
    "transcribing": lambda a, t: a.show_transcribing(t),
    "done": lambda a, t: a.show_done(t, "hello world " * 10),
    "error": lambda a, t: a.show_error(t, "No microphone found"),
    "message": lambda a, t: a.show_message(t, "Loading model…"),
}


@pytest.mark.parametrize("mode", ["dark", "light"])
@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("state", list(STATES))
def test_render_every_state(mode, scale, state):
    anim, t = _scene(mode, scale, STATES[state])
    w, op, off, ops = anim.scene(t)
    frame = anim.r.render(w, ops, op)
    cw, ch = anim.r.canvas_size(w)
    assert frame.dtype == np.uint8
    assert frame.shape == (ch, cw, 4)
    assert (frame[..., :3] <= frame[..., 3:4]).all(), "frame must be premultiplied"
    assert frame[0, 0, 3] == 0 and frame[-1, -1, 3] == 0           # corners are transparent
    cy, cx = anim.r.mt + anim.r.h // 2, anim.r.mx + int(w) // 2
    assert frame[cy, cx, 3] >= 230                                 # glass is ~opaque
    img = frame_to_image(frame)
    assert img.mode == "RGBA" and img.size == (cw, ch)
    assert ops, "every state draws content"
    assert anim.r.h == round(44 * scale)


def test_render_widths_and_slices_match_direct_build():
    r = PillRenderer("dark", 1.5)
    for w in (r.h, r._wb - 5, r._wb, r._wb + 1, 400):
        base, cov, base_u8 = r._base_for(w)
        assert base.shape[1] == w + 2 * r.mx
    direct, _ = r._build_base(400)
    sliced = r._base_for(400)[0]
    assert np.abs(direct - sliced).max() < 2e-3                    # 3-slice stretch == full render


def test_opacity_scales_frame():
    anim, t = _scene(setup=STATES["done"])
    w, _, _, ops = anim.scene(t)
    full = anim.r.render(w, ops, 1.0).astype(int)
    half = anim.r.render(w, ops, 0.5).astype(int)
    assert np.abs(half - full // 2).max() <= 1
    assert anim.r.render(w, ops, 0.0).max() == 0


def test_frame_cost_is_small():
    anim, t = _scene(scale=1.5, setup=STATES["recording"])
    t0 = time.perf_counter()
    for _ in range(30):
        t += DT
        anim.tick(t)
        anim.render(t)
    per = (time.perf_counter() - t0) / 30
    assert per < 0.015, f"{per * 1000:.1f} ms per frame"


def test_fit_text_truncates():
    r = PillRenderer("dark", 1.0)
    s = r.fit_text("word " * 50)
    assert s.endswith("…") and len(s) <= ov.DONE_MAX_CHARS
    assert r.fit_text("  hi\n there ") == "hi there"
    assert r.measure(r.fit_text("W" * 40, max_chars=40)) <= ov.MAX_TEXT_W + 1


def test_format_helpers():
    assert ov.format_hint("ctrl+alt+space") == "Ctrl + Alt + Space"
    assert ov.format_hint("Press F9 to stop") == "Press F9 to stop"
    assert ov.format_hint("") == ""
    assert ov.format_elapsed(0) == "00:00"
    assert ov.format_elapsed(67.9) == "01:07"


# ── animator ─────────────────────────────────────────────────────────────────

def test_lifecycle_enter_morph_done_autohide():
    anim = OverlayAnimator(PillRenderer("dark", 1.0))
    assert anim.is_hidden(0.0)
    anim.show_recording(0.0, "ctrl+alt+space")
    assert anim.fresh and not anim.is_hidden(0.0)
    t = 0.0
    while t < 1.0:
        t += DT
        anim.feed_levels([0.8])
        assert anim.tick(t)                                        # recording animates continuously
    assert anim.opacity.value(t) == 1.0
    assert anim._heights.max() > anim.r.bar_min + 4                # level drives the bars
    rec_w = anim.width.x
    anim.show_transcribing(t)
    for _ in range(40):
        t += DT
        anim.tick(t)
    assert anim.top.kind == "live" and anim.top.morph.value(t) == 1.0
    assert anim.width.x == anim.width.target != rec_w                # width springs to the label layout
    anim.show_done(t, "hi")
    t_done = t
    while t < t_done + 3.0 and not anim.is_hidden(t):
        t += DT
        anim.tick(t)
    assert anim.is_hidden(t)
    assert t - t_done == pytest.approx(ov.DONE_HOLD_S + ov.XFADE_IN_S + ov.EXIT_S, abs=0.1)
    assert anim.tick(t + 1) is False
    assert anim.layers == []


def test_notice_holds_then_hides_and_interrupted_exit_recovers():
    anim = OverlayAnimator(PillRenderer("light", 1.0), reduced_motion=True)
    anim.show_error(0.0, "boom")
    assert anim.slide.value(0.0) == 0.0                            # reduced motion: no slide
    t = 0.0
    while t < 2.0:
        t += DT
        anim.tick(t)
    assert not anim.is_hidden(t)
    anim.hide(t)
    t += 0.05
    anim.tick(t)
    assert 0 < anim.opacity.value(t) < 1
    anim.show_message(t, "back")                                   # interrupt the exit
    for _ in range(30):
        t += DT
        anim.tick(t)
    assert anim.opacity.value(t) == 1.0 and anim.top.kind == "message"


def test_feed_levels_is_robust():
    anim = OverlayAnimator(PillRenderer("dark", 1.0))
    anim.show_recording(0.0)
    anim.feed_levels([float("nan")])
    anim.feed_levels([5.0, -1.0])
    anim.feed_levels([])
    t = 0.0
    for _ in range(10):
        t += DT
        anim.tick(t)
    assert np.isfinite(anim._heights).all()
    assert anim._heights.max() <= anim.r.bar_max + 1e-3


def test_set_renderer_rescales():
    anim = OverlayAnimator(PillRenderer("dark", 1.0))
    anim.show_done(0.0, "hello")
    anim.tick(0.5)
    w1 = anim.width.target
    anim.set_renderer(PillRenderer("dark", 2.0))
    assert anim.width.target == pytest.approx(w1 * 2)


# ── public API / window ──────────────────────────────────────────────────────

def test_api_before_start_and_after_stop_is_noop():
    o = Overlay(position="nowhere", theme="dark")
    calls = [
        lambda: o.show_recording("ctrl+alt+space"), lambda: o.set_level(0.5), o.show_transcribing,
        lambda: o.show_done("x"), lambda: o.show_error("x"), lambda: o.show_message("x"), o.hide,
        lambda: o.set_position("top"), lambda: o.set_theme("light"), o.stop,
    ]
    for c in calls:
        c()
    assert o._position == "top" and o._theme == "light"
    o.start()
    o.stop()
    for c in calls:
        c()
    o.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 layered window")
def test_start_stop_lifecycle_and_threading():
    before = threading.active_count()
    o = Overlay()
    o.start()
    o.start()                                                      # idempotent
    deadline = time.time() + 3
    while o._hwnd is None and not o.failed and time.time() < deadline:
        time.sleep(0.01)
    assert o._hwnd or o.failed
    # hammer the API from several threads
    def worker():
        for i in range(50):
            o.set_level(i / 50)
        o.show_message("Loading model…")
        o.hide()

    ts = [threading.Thread(target=worker) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    o.show_recording("ctrl+alt+space")
    o.set_theme("light")
    o.set_position("top")
    o.show_transcribing()
    o.show_done("hello")
    time.sleep(0.15)
    o.hide()
    t0 = time.perf_counter()
    o.stop()
    assert time.perf_counter() - t0 < 2.5
    assert o._thread is None
    assert o._hwnd is None
    assert threading.active_count() <= before
    # restartable
    o.start()
    o.show_error("again")
    time.sleep(0.05)
    o.stop()
    assert o._thread is None
