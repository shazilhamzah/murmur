import math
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


# ── live captions ────────────────────────────────────────────────────────────

LONG = ("so I was thinking we should refactor the auth middleware to use the new session store and then "
        "add integration tests for the login flow because the old implementation keeps timing out")


def _captioning(mode="dark", scale=1.0, text=LONG, run=0.6, reduced=False):
    anim = OverlayAnimator(PillRenderer(mode, scale), reduced_motion=reduced)
    anim.show_recording(0.0, "ctrl+alt+space")
    t = 0.0
    for _ in range(6):
        t += DT
        anim.tick(t)
    anim.set_caption(t, text)
    end = t + run
    while t < end:
        t += DT
        anim.feed_levels([0.5])
        anim.tick(t)
    return anim, t


def test_set_caption_before_start_and_after_stop_is_noop():
    o = Overlay()
    o.set_caption("hello there")
    o.set_caption("")
    o.set_caption(None)                                            # type: ignore[arg-type]
    o.start()
    o.stop()
    o.set_caption("after stop")
    assert o._cmds.empty() or not o._running


@pytest.mark.parametrize("scale", [1.0, 1.25, 2.0])
@pytest.mark.parametrize("mode", ["dark", "light"])
def test_caption_card_sizes(mode, scale):
    r = PillRenderer(mode, scale)
    anim, t = _captioning(mode, scale, "short caption")
    w, op, off, ops = anim.scene(t)
    card = [o for o in ops if o[0] == "card"]
    assert card and any(o[0] == "caption" for o in ops)
    hgt, radius = card[0][1], card[0][2]
    lh = anim.r.cap_lh
    expect_h = round(ov.CAP_TOP * scale) + lh + round(ov.CAP_PAD_B * scale)
    assert hgt == pytest.approx(expect_h)                          # one line
    assert radius == pytest.approx(ov.CARD_R * scale)
    assert w == pytest.approx(anim.card_width())
    assert anim.card_width() == pytest.approx(math.floor(ov.CARD_W * scale))
    frame = anim.r.render(w, ops, op)
    cw, ch = anim.r.canvas_size(w, hgt)
    assert frame.shape == (ch, cw, 4)
    assert ch == round(hgt) + anim.r.mt + anim.r.mb
    assert (frame[..., :3] <= frame[..., 3:4]).all()
    assert frame[0, 0, 3] == 0 and frame[-1, -1, 3] == 0
    # 3 lines max, then the card stops growing
    anim2, t2 = _captioning(mode, scale, LONG * 3)
    assert len(anim2._caption.lines) > ov.CAP_MAX_LINES
    h3 = round(ov.CAP_TOP * scale) + 3 * lh + round(ov.CAP_PAD_B * scale)
    assert anim2.card_shape(t2)[0] == pytest.approx(h3)
    assert anim2._caption.scroll.value(t2) == len(anim2._caption.lines) - ov.CAP_MAX_LINES
    w2, op2, _, ops2 = anim2.scene(t2)
    cap = next(o for o in ops2 if o[0] == "caption")
    assert cap[5] == 1.0                                           # top line fades when overflowing
    assert anim2.r.render(w2, ops2, op2).shape[0] == round(h3) + anim2.r.mt + anim2.r.mb


def test_card_width_clamped_to_work_area():
    anim, t = _captioning(scale=1.0)
    anim.card_max_w = 1024 * ov.CARD_MAX_FRAC
    assert anim.card_width() == math.floor(1024 * ov.CARD_MAX_FRAC)
    for _ in range(40):
        t += DT
        anim.tick(t)
    assert anim.width.x == pytest.approx(anim.card_width())
    wrap_w = anim.card_width() - 2 * ov.CAP_PAD_X
    for a, b in anim._caption.lines:                               # relaid out at the new width
        assert anim.r.measure(anim._caption.text[a:b], "caption") <= wrap_w + 1


def test_card_grows_up_and_collapses_smoothly():
    anim, t = _captioning(text="one line")
    h1 = anim.card_shape(t)[0]
    anim.set_caption(t, LONG)
    for _ in range(3):
        t += DT
        anim.tick(t)
    mid = anim.card_shape(t)[0]
    assert h1 < mid < anim._h_goal                                 # eases, doesn't jump
    for _ in range(30):
        t += DT
        anim.tick(t)
    assert anim.card_shape(t)[0] == anim._h_goal > h1


@pytest.mark.parametrize("clear", ["recording", "done", "error", "message", "hide", "empty"])
def test_caption_cleared_by_state_changes(clear):
    anim, t = _captioning()
    assert anim.caption_text == " ".join(LONG.split())
    {"recording": lambda: anim.show_recording(t, "x"), "done": lambda: anim.show_done(t, "ok"),
     "error": lambda: anim.show_error(t, "bad"), "message": lambda: anim.show_message(t, "hi"),
     "hide": lambda: anim.hide(t), "empty": lambda: anim.set_caption(t, "")}[clear]()
    assert anim.caption_text == ""
    for _ in range(40):
        t += DT
        anim.tick(t)
    if clear != "hide":
        assert anim.card_shape(t)[0] == anim.r.h                   # back to a plain pill
        w, op, off, ops = anim.scene(t)
        assert not any(o[0] in ("card", "caption") for o in ops)
    else:
        assert anim.is_hidden(t)
    # a new session starts empty
    anim.show_recording(t, "x")
    t += DT
    anim.tick(t)
    assert anim.caption_text == ""


def test_caption_survives_transcribing_and_is_ignored_when_not_live():
    anim, t = _captioning()
    anim.show_transcribing(t)
    for _ in range(20):
        t += DT
        anim.tick(t)
    assert anim.caption_text and any(o[0] == "caption" for o in anim.scene(t)[3])
    anim.show_done(t, "ok")
    anim.set_caption(t, "late update")                             # after done: ignored
    assert anim.caption_text == ""
    fresh = OverlayAnimator(PillRenderer("dark", 1.0))
    fresh.set_caption(0.0, "hidden")                               # hidden: ignored
    assert fresh.caption_text == ""


def test_only_changed_words_fade_and_last_word_is_tentative():
    anim, t = _captioning(text="hello there my friend", run=0.5)
    c = anim._caption
    assert np.isinf(c.conf[-1])                                    # newest word tentative
    old_born = c.born.copy()
    anim.set_caption(t, "hello their my friend and more")         # revise one word, append two
    assert (c.born[:5] == old_born[:5]).all()                      # "hello" untouched
    assert c.born[6] == t                                          # "their" re-fades
    i = c.text.index("my friend")
    assert (c.born[i:i + 9] == old_born[i - 0:i + 9]).all()        # unchanged words keep their time
    assert c.conf[i + 3] == t                                      # "friend" now confirmed
    assert np.isinf(c.conf[-1]) and c.born[-1] == t
    assert anim._caption_fading(t + 0.01)
    assert not anim._caption_fading(t + ov.CAP_FADE_S + ov.CAP_STAGGER_S + 0.01)
    # mid-fade the caption op carries per-char alpha
    cap = next(o for o in anim.scene(t + 0.05)[3] if o[0] == "caption")
    assert any(line[2] is not None and line[2].min() < 0.9 for line in cap[9])


def test_reduced_motion_swaps_without_fades():
    anim, t = _captioning(text="hello", run=0.05, reduced=True)
    assert anim.card_shape(t)[0] == anim._h_goal                   # no height tween
    anim.set_caption(t, "hello world and much more text " * 6)
    t += DT
    anim.tick(t)
    assert anim.card_shape(t)[0] == anim._h_goal
    assert not anim._caption.scroll.active(t)
    cap = next(o for o in anim.scene(t)[3] if o[0] == "caption")
    assert all(line[2] is None for line in cap[9])                 # no per-char fade


@pytest.mark.parametrize("scale", [1.0, 1.25, 2.0])
def test_wrap_breaks_long_words_without_overflow(scale):
    r = PillRenderer("dark", scale)
    width = 300 * scale
    url = "https://example.com/" + "a-very-long-path-segment/" * 12 + "?q=1"
    text = f"see {url} and {'x' * 200} done"
    lines = r.wrap_caption(text, width)
    assert len(lines) > 4
    covered = "".join(text[a:b].replace(" ", "") for a, b in lines)
    assert covered == text.replace(" ", "")                        # nothing lost, only spaces dropped
    for a, b in lines:
        assert b > a
        assert r.measure(text[a:b], "caption") <= width
    assert r.wrap_caption("", width) == []
    assert r.wrap_caption("W", 1.0) == [(0, 1)]                    # never an empty/infinite loop


def test_long_url_caption_renders_inside_card():
    anim, t = _captioning(text="https://example.com/" + "segment/" * 40, run=0.5)
    w, op, off, ops = anim.scene(t)
    frame = anim.r.render(w, ops, op)
    r = anim.r
    # nothing drawn outside the glass: the shadow margins match the plain card canvas exactly
    plain = r.render(w, [o for o in ops if o[0] == "card"], op)
    assert np.array_equal(frame[:, :r.mx + 2], plain[:, :r.mx + 2])
    assert np.array_equal(frame[:, -(r.mx + 2):], plain[:, -(r.mx + 2):])
    assert not np.array_equal(frame, plain)


def test_incremental_layout_matches_full_wrap_and_caches():
    anim = OverlayAnimator(PillRenderer("dark", 1.25))
    anim.show_recording(0.0)
    t = 0.0
    words = (LONG + " " + LONG).split()
    for k in range(1, len(words) + 1):
        text = " ".join(words[:k])
        if k % 5 == 0:
            text = text.replace("the", "a", 1)                    # early revisions too
        anim.set_caption(t, text)
        t += DT
        anim.tick(t)
        c = anim._caption
        assert c.lines == anim.r.wrap_caption(c.text, anim._caption_wrap_width())
    r = anim.r
    line = c.text[c.lines[-1][0]:c.lines[-1][1]]
    assert r.char_offsets(line) is r.char_offsets(line)            # per-line offsets cached
    offs = r.char_offsets(line)
    assert len(offs) == len(line) + 1 and offs[-1] == pytest.approx(r.measure(line, "caption"), abs=0.5)
    assert np.all(np.diff(offs) >= 0)
    assert r._text_mask(line, "caption")[0] is r._text_mask(line, "caption")[0]
    # steady frames reuse the stitched card canvas
    for _ in range(3):
        t += DT
        anim.tick(t)
        anim.render(t)
    n = len(r._card_tpl)
    assert 1 <= len(r._card_cache) <= 3 and n >= 1
    for _ in range(5):
        t += DT
        anim.tick(t)
        anim.render(t)
    assert len(r._card_tpl) == n


def test_card_stitch_matches_exact_build():
    r = PillRenderer("dark", 1.25)
    for ph in (int(r.h * 2.2), 150, 260):
        out, region = r._card_canvas(700, ph, r.card_r)
        base, _ = r._build_base(700, ph, r.card_r)
        exact = (base * 255.0 + 0.5).astype(np.uint8)
        assert out.shape == exact.shape
        assert np.abs(out.astype(int) - exact).max() <= 2
        assert np.abs(region - base[r.mt:r.mt + ph, r.mx:r.mx + 700]).max() < 0.01


def test_caption_frame_cost_is_small():
    anim = OverlayAnimator(PillRenderer("dark", 1.25))
    anim.show_recording(0.0, "ctrl+alt+space")
    words = (LONG + " " + LONG).split()
    t, k, nxt, times = 0.0, 0, 0.3, []
    while t < 6.0:
        t += DT
        if t >= nxt and k < len(words):
            k += 2
            anim.set_caption(t, " ".join(words[:k]))
            nxt = t + 0.2
        anim.feed_levels([0.5])
        t0 = time.perf_counter()
        anim.tick(t)
        anim.render(t)
        times.append(time.perf_counter() - t0)
    med = sorted(times[60:])[len(times[60:]) // 2]
    assert med < 0.008, f"{med * 1000:.1f} ms median per caption frame"


def test_set_renderer_rescales_caption():
    anim, t = _captioning(text=LONG)
    h1 = anim.card_shape(t)[0]
    anim.set_renderer(PillRenderer("dark", 2.0))
    for _ in range(30):
        t += DT
        anim.tick(t)
    assert anim.card_shape(t)[0] == pytest.approx(
        round(ov.CAP_TOP * 2) + min(3, len(anim._caption.lines)) * anim.r.cap_lh + round(ov.CAP_PAD_B * 2))
    assert anim.card_shape(t)[0] > h1


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 layered window")
def test_window_captions_lifecycle():
    o = Overlay(position="bottom")
    o.start()
    deadline = time.time() + 3
    while o._hwnd is None and not o.failed and time.time() < deadline:
        time.sleep(0.01)
    o.show_recording("ctrl+alt+space")
    words = LONG.split()
    for k in range(1, len(words), 3):
        o.set_caption(" ".join(words[:k]))
        time.sleep(0.01)
    o.set_position("top")
    o.show_transcribing()
    o.set_caption(LONG)
    time.sleep(0.1)
    o.show_done("ok")
    o.set_caption("ignored")
    time.sleep(0.05)
    t0 = time.perf_counter()
    o.stop()
    assert time.perf_counter() - t0 < 2.5
    assert o._thread is None and not o.failed
    o.set_caption("after stop")
