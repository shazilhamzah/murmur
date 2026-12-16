"""Render every overlay state (dark + light) to PNGs, or show the real window.

    python scripts/preview_overlay.py OUTDIR [--scale 2] [--only pill|captions]
                                             [--live] [--live-captions] [--seconds 8] [--capture]

PNG previews go through the exact code path the window uses
(``OverlayAnimator`` → ``PillRenderer.render`` → premultiplied BGRA), driven by
a simulated clock, then un-premultiplied for saving.

Outputs: ``<theme>_<state>.png`` (transparent), ``sheet_<theme>.png`` (every
state on a desktop-like backdrop), ``icons.png`` (tray icons, enlarged),
``<theme>_caption_<state>.png`` + ``sheet_captions_<theme>.png`` (live-caption
card states) and, with ``--live --capture``, ``live_*.png`` crops of the real
on-screen window.

``--live-captions`` shows the real window with a simulated, growing (and
occasionally revised) transcript for ``--seconds``, then stops it.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from speakkkk import theme as T  # noqa: E402
from speakkkk.icons import STATES as ICON_STATES, tray_icon  # noqa: E402
from speakkkk.overlay import Overlay, OverlayAnimator, PillRenderer, frame_to_image  # noqa: E402

DT = 1 / 60
SAMPLE_TEXT = "Refactor the auth middleware to use the new session store and add tests"
TRANSCRIPT = ("So I was thinking we should refactor the auth middleware to use the new session store, "
              "then add integration tests for the login flow, because the old implementation keeps "
              "timing out on slow networks and users have been complaining about it for weeks. "
              "Let's make it the top priority for this sprint and ship it by Friday.")


def transcript_steps(text: str = TRANSCRIPT, words_per_step: int = 2) -> list[str]:
    """Growing partial transcripts, with a few model-style revisions of recent words."""
    words = text.split()
    out = []
    for k in range(words_per_step, len(words) + words_per_step, words_per_step):
        part = words[:k]
        if k % 7 == 3 and len(part) > 2:                     # a tentative mishearing …
            out.append(" ".join(part[:-1] + [part[-1].lower().rstrip(",.") + "s"]))
        out.append(" ".join(part))                          # … that the next pass fixes
    return out


def speech_level(t: float, rng: random.Random) -> float:
    syll = abs(math.sin(2 * math.pi * 2.6 * t)) ** 1.5
    phrase = 0.55 + 0.45 * math.sin(2 * math.pi * 0.45 * t + 1.0)
    gap = 0.15 if (t % 2.2) > 1.8 else 1.0
    return max(0.0, min(1.0, 0.08 + 0.75 * syll * phrase * gap + rng.uniform(-0.05, 0.05)))


class Sim:
    def __init__(self, mode: str, scale: float) -> None:
        self.anim = OverlayAnimator(PillRenderer(mode, scale))
        self.t = 0.0
        self.rng = random.Random(7)
        self.speaking = False

    def run(self, seconds: float) -> None:
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t += DT
            if self.speaking:
                self.anim.feed_levels([speech_level(self.t, self.rng)])
            self.anim.tick(self.t)

    def image(self) -> Image.Image:
        w, op, off, ops = self.anim.scene(self.t)
        return frame_to_image(self.anim.r.render(w, ops, op))


def scenarios(mode: str, scale: float) -> list[tuple[str, Image.Image]]:
    out = []

    def rec(seconds: float, speaking: bool = True) -> Sim:
        sim = Sim(mode, scale)
        sim.anim.show_recording(sim.t, "ctrl+alt+space")
        sim.speaking = speaking
        sim.run(seconds)
        return sim

    out.append(("recording", rec(7.35).image()))
    out.append(("recording_silent", rec(1.2, speaking=False).image()))
    sim = rec(0.09)
    out.append(("enter_midway", sim.image()))
    sim = rec(3.0)
    sim.anim.show_transcribing(sim.t)
    sim.speaking = False
    sim.run(0.10)
    out.append(("morph_midway", sim.image()))
    sim.run(0.55)
    out.append(("transcribing", sim.image()))
    sim.anim.show_done(sim.t, SAMPLE_TEXT)
    sim.run(0.5)
    out.append(("done", sim.image()))
    sim2 = Sim(mode, scale)
    sim2.anim.show_done(0.0, "Ship it.")
    sim2.run(0.5)
    out.append(("done_short", sim2.image()))
    sim3 = Sim(mode, scale)
    sim3.anim.show_error(0.0, "No microphone found")
    sim3.run(0.5)
    out.append(("error", sim3.image()))
    sim4 = Sim(mode, scale)
    sim4.anim.show_message(0.0, "Loading model…")
    sim4.run(0.5)
    out.append(("message_loading", sim4.image()))
    sim5 = Sim(mode, scale)
    sim5.anim.show_message(0.0, "Copied to clipboard")
    sim5.run(0.5)
    out.append(("message", sim5.image()))
    return out


def caption_scenarios(mode: str, scale: float) -> list[tuple[str, Image.Image]]:
    """Live-caption card states, all through OverlayAnimator → PillRenderer.render."""
    out = []
    words = TRANSCRIPT.split()

    def dictate(n_words: int, settle: float = 0.6, step_s: float = 0.22) -> Sim:
        sim = Sim(mode, scale)
        sim.anim.show_recording(sim.t, "ctrl+alt+space")
        sim.speaking = True
        sim.run(0.4)
        for k in range(2, n_words + 2, 2):
            sim.anim.set_caption(sim.t, " ".join(words[:min(k, n_words)]))
            sim.run(step_s)
        sim.run(settle)
        return sim

    out.append(("1_line", dictate(6).image()))
    out.append(("2_lines", dictate(16).image()))
    out.append(("3_lines", dictate(26).image()))
    sim = dictate(len(words) - 8)
    out.append(("overflow", sim.image()))
    # mid-fade: an update just landed (new words + a revised tentative word), 70 ms in
    sim.anim.set_caption(sim.t, " ".join(words[:len(words) - 5]) + " shipped")
    sim.run(0.07)
    out.append(("mid_fade", sim.image()))
    sim.run(0.5)
    out.append(("tentative_word", sim.image()))
    # scrolling: a new line pushes the transcript up (~half-way through the ease)
    sim = dictate(26, settle=0.6)
    sim.anim.set_caption(sim.t, " ".join(words[:34]))
    sim.run(0.05)
    out.append(("scroll_midway", sim.image()))
    # pill → card morph, ~90 ms after the first caption
    sim = Sim(mode, scale)
    sim.anim.show_recording(0.0, "ctrl+alt+space")
    sim.speaking = True
    sim.run(1.0)
    sim.anim.set_caption(sim.t, " ".join(words[:5]))
    sim.run(0.09)
    out.append(("morph_midway", sim.image()))
    # transcribing keeps the caption
    sim = dictate(30)
    sim.anim.show_transcribing(sim.t)
    sim.speaking = False
    sim.run(0.7)
    out.append(("transcribing", sim.image()))
    # long unbreakable word (URL) wraps by characters
    sim = Sim(mode, scale)
    sim.anim.show_recording(0.0, "ctrl+alt+space")
    sim.run(0.3)
    sim.anim.set_caption(sim.t, "open https://example.com/really/long/path/that/never/ends/"
                                "with-a-query?and=parameters&that=go&on=forever ok")
    sim.run(0.8)
    out.append(("long_url", sim.image()))
    # card collapses back into the pill on done
    sim = dictate(20)
    sim.anim.show_done(sim.t, "Refactor the auth middleware…")
    sim.run(0.05)
    out.append(("collapse_midway", sim.image()))
    return out


def backdrop(mode: str, w: int, h: int) -> Image.Image:
    """A soft, wallpaper-ish gradient so translucency and shadow read as on a desktop."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    if mode == "dark":
        a, b = (28, 32, 44), (58, 52, 70)
    else:
        a, b = (214, 224, 240), (240, 232, 226)
    for y in range(h):
        for x in range(0, w):
            t = (x / w * 0.6 + y / h * 0.4)
            px[x, y] = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
    return img.convert("RGBA")


def sheet(mode: str, shots: list[tuple[str, Image.Image]], scale: float) -> Image.Image:
    pad = int(24 * scale)
    width = max(im.width for _, im in shots) + 2 * pad
    height = sum(im.height for _, im in shots) + pad * (len(shots) + 1)
    bg = backdrop(mode, width, height)
    d = ImageDraw.Draw(bg)
    y = pad
    label_font = T.load_font(11 * scale, 400)
    for name, im in shots:
        bg.alpha_composite(im, ((width - im.width) // 2, y))
        d.text((pad // 2, y + pad // 3), name, font=label_font,
               fill=(255, 255, 255, 110) if mode == "dark" else (0, 0, 0, 110))
        y += im.height + pad
    return bg


def icons_sheet() -> Image.Image:
    cell = 128 + 16 + 64 + 24
    w = len(ICON_STATES) * cell + 16
    out = Image.new("RGBA", (w, 2 * 176), (0, 0, 0, 255))
    for ri, (mode, bg) in enumerate((("dark", (32, 32, 32, 255)), ("light", (238, 238, 238, 255)))):
        y = ri * 176
        out.paste(Image.new("RGBA", (w, 176), bg), (0, y))
        x = 16
        for s in ICON_STATES:
            out.alpha_composite(tray_icon(s, mode, 64).resize((128, 128), Image.NEAREST), (x, y + 24))
            x += 128 + 16
            out.alpha_composite(tray_icon(s, mode, 16).resize((64, 64), Image.NEAREST), (x, y + 24))
            out.alpha_composite(tray_icon(s, mode, 16), (x + 24, y + 112))
            x += 64 + 24
    return out


def caption_frame_cost(scale: float) -> tuple[float, float]:
    """Median / p95 ms per frame (tick + render) during a simulated dictation with captions."""
    sim = Sim("dark", scale)
    sim.anim.show_recording(0.0, "ctrl+alt+space")
    sim.speaking = True
    steps = transcript_steps()
    times, nxt, i = [], 0.3, 0
    while sim.t < 10.0:
        sim.t += DT
        if sim.t >= nxt and i < len(steps):
            sim.anim.set_caption(sim.t, steps[i])
            i += 1
            nxt = sim.t + 0.22
        sim.anim.feed_levels([speech_level(sim.t, sim.rng)])
        t0 = time.perf_counter()
        sim.anim.tick(sim.t)
        w, op, off, ops = sim.anim.scene(sim.t)
        sim.anim.r.render(w, ops, op)
        times.append(time.perf_counter() - t0)
    times = sorted(times[60:])
    return times[len(times) // 2] * 1000, times[int(len(times) * 0.95)] * 1000


def render_caption_pngs(outdir: Path, scale: float) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for mode in ("dark", "light"):
        t0 = time.perf_counter()
        shots = caption_scenarios(mode, scale)
        for name, im in shots:
            im.save(outdir / f"{mode}_caption_{name}.png")
        sheet(mode, shots, scale).save(outdir / f"sheet_captions_{mode}.png")
        print(f"{mode}: {len(shots)} caption states in {time.perf_counter() - t0:.2f}s")
    for s in sorted({1.25, scale}):
        med, p95 = caption_frame_cost(s)
        print(f"caption frame cost @ {s:g}x: median {med:.2f} ms, p95 {p95:.2f} ms")
    print(f"wrote caption PNGs to {outdir}")


def render_pngs(outdir: Path, scale: float) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for mode in ("dark", "light"):
        t0 = time.perf_counter()
        shots = scenarios(mode, scale)
        for name, im in shots:
            im.save(outdir / f"{mode}_{name}.png")
        sheet(mode, shots, scale).save(outdir / f"sheet_{mode}.png")
        print(f"{mode}: {len(shots)} states in {time.perf_counter() - t0:.2f}s")
    icons_sheet().save(outdir / "icons.png")
    # Per-frame cost at this scale (recording state, steady)
    sim = Sim("dark", scale)
    sim.anim.show_recording(0.0, "ctrl+alt+space")
    sim.speaking = True
    sim.run(1.0)
    n, t0 = 120, time.perf_counter()
    for _ in range(n):
        sim.t += DT
        sim.anim.feed_levels([speech_level(sim.t, sim.rng)])
        sim.anim.tick(sim.t)
        w, op, off, ops = sim.anim.scene(sim.t)
        sim.anim.r.render(w, ops, op)
    print(f"frame cost @ {scale:g}x: {(time.perf_counter() - t0) / n * 1000:.2f} ms")
    print(f"wrote PNGs to {outdir}")


def live(seconds: float, capture_dir: Path | None, theme: str, position: str) -> None:
    ov = Overlay(position=position, theme=theme)
    ov.start()
    stop = threading.Event()
    rng = random.Random(1)

    def feed() -> None:
        t0 = time.perf_counter()
        while not stop.is_set():
            ov.set_level(speech_level(time.perf_counter() - t0, rng))
            time.sleep(1 / 30)

    def snap(name: str) -> None:
        if capture_dir is None or ov._hwnd is None:
            return
        try:
            from PIL import ImageGrab

            from speakkkk.overlay import W, _GetWindowRect, _IsWindowVisible
            import ctypes

            rc = W.RECT()
            _GetWindowRect(ov._hwnd, ctypes.byref(rc))
            vis = bool(_IsWindowVisible(ov._hwnd))
            img = ImageGrab.grab(bbox=(rc.left, rc.top, rc.right, rc.bottom), all_screens=True,
                                 include_layered_windows=True)
            img.save(capture_dir / f"live_{name}.png")
            print(f"  captured {name}: rect=({rc.left},{rc.top},{rc.right},{rc.bottom}) visible={vis}")
        except Exception as exc:  # pragma: no cover - diagnostics only
            print(f"  capture failed: {exc}")

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    k = max(0.5, seconds / 8.0)
    try:
        print("live: recording")
        ov.show_recording("ctrl+alt+space")
        time.sleep(2.5 * k)
        snap("recording")
        print("live: transcribing")
        ov.show_transcribing()
        time.sleep(1.2 * k)
        snap("transcribing")
        print("live: done")
        ov.show_done(SAMPLE_TEXT)
        time.sleep(0.6 * k)
        snap("done")
        time.sleep(1.2 * k)
        print("live: error")
        ov.show_error("No microphone found")
        time.sleep(1.3 * k)
        snap("error")
        print("live: message")
        ov.show_message("Loading model…")
        time.sleep(1.2 * k)
        ov.hide()
        time.sleep(0.3)
    finally:
        stop.set()
        t0 = time.perf_counter()
        ov.stop()
        alive = ov._thread is not None and ov._thread.is_alive()
        print(f"live: stopped in {(time.perf_counter() - t0) * 1000:.0f} ms, failed={ov.failed}, "
              f"thread_alive={alive}, threads={[t.name for t in threading.enumerate()]}")


def live_captions(seconds: float, theme: str, position: str) -> None:
    """Real window: recording with a growing, occasionally revised transcript, then transcribing → done."""
    ov = Overlay(position=position, theme=theme)
    ov.start()
    stop = threading.Event()
    rng = random.Random(3)
    steps = transcript_steps()

    def feed() -> None:
        t0 = time.perf_counter()
        while not stop.is_set():
            ov.set_level(speech_level(time.perf_counter() - t0, rng))
            time.sleep(1 / 30)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    try:
        print("live-captions: recording")
        ov.show_recording("ctrl+alt+space")
        time.sleep(0.4)
        talk = max(1.0, seconds - 2.2)
        period = talk / len(steps)                          # ≈ 3–6 updates/s for the default 8 s
        print(f"live-captions: {len(steps)} caption updates, one every {period * 1000:.0f} ms")
        t0 = time.perf_counter()
        for i, text in enumerate(steps):
            ov.set_caption(text)
            time.sleep(max(0.0, t0 + (i + 1) * period - time.perf_counter()))
        print("live-captions: transcribing")
        ov.show_transcribing()
        ov.set_caption(TRANSCRIPT)
        time.sleep(0.9)
        print("live-captions: done")
        ov.show_done(TRANSCRIPT)
        time.sleep(0.9)
        ov.hide()
        time.sleep(0.3)
    finally:
        stop.set()
        t0 = time.perf_counter()
        ov.stop()
        alive = ov._thread is not None and ov._thread.is_alive()
        print(f"live-captions: stopped in {(time.perf_counter() - t0) * 1000:.0f} ms, failed={ov.failed}, "
              f"thread_alive={alive}, threads={[t.name for t in threading.enumerate()]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--scale", type=float, default=2.0, help="DPI scale for PNGs (2 = 200%%)")
    ap.add_argument("--only", choices=("pill", "captions"), help="render just one group of PNGs")
    ap.add_argument("--live", action="store_true", help="also show the real window cycling states")
    ap.add_argument("--live-captions", action="store_true",
                    help="show the real window with a simulated growing transcript")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--capture", action="store_true", help="with --live: save crops of the real window")
    ap.add_argument("--theme", default="dark")
    ap.add_argument("--position", default="bottom")
    args = ap.parse_args()
    if args.only != "captions":
        render_pngs(args.outdir, args.scale)
    if args.only != "pill":
        render_caption_pngs(args.outdir, args.scale)
    if args.live:
        live(args.seconds, args.outdir if args.capture else None, args.theme, args.position)
    if args.live_captions:
        live_captions(args.seconds, args.theme, args.position)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
