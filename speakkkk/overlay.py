"""Floating status pill — a click-through, never-focused, per-pixel-alpha overlay.

Architecture
------------
``PillRenderer``    pure rendering: palette + DPI scale → premultiplied BGRA
                    numpy frames (PIL for text/sprites, numpy for compositing).
``OverlayAnimator`` pure state + motion: commands and a clock in, a "scene"
                    (pill width, opacity, slide offset, draw ops) out.
``Overlay``         public, thread-safe API.  Owns a UI thread with a Win32
                    layered window (``UpdateLayeredWindow``) and its own
                    message loop; animates at ~60 fps while visible and sleeps
                    in ``MsgWaitForMultipleObjectsEx`` while hidden.

The renderer and animator have no Win32 dependencies, so
``scripts/preview_overlay.py`` and the tests use exactly the code path the
window uses.
"""

from __future__ import annotations

import collections
import ctypes
import itertools
import logging
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import theme as _theme

log = logging.getLogger(__name__)

__all__ = ["Overlay", "PillRenderer", "OverlayAnimator", "premultiply", "unpremultiply", "frame_to_image"]

# ── Metrics (px @ 100 % DPI, multiplied by the monitor scale) ────────────────

HEIGHT = 44
EDGE_MARGIN = 28          # pill ↔ work-area edge
SLIDE_IN = 8              # enter slide distance
SLIDE_OUT = 4             # exit drift
ENTER_GROW = 16           # pill starts this much narrower and springs open
N_BARS = 24
BAR_W = 3
BAR_GAP = 2
BAR_MAX = 22
LEAD_CX = 22              # leading dot / icon center = center of the left cap
DOT_R = 4
ICON_D = 20
SPINNER_R = 7
GAP_LEAD = 10             # dot edge → bars
GAP = 12                  # between groups
GAP_ICON = 10             # icon edge → text
PAD_END = 20              # last element → right edge
MIN_WIDTH = 128
MAX_TEXT_W = 300
TEXT_PX = 13
HINT_PX = 12
DONE_MAX_CHARS = 40

ENTER_S = _theme.DURATION_ENTER_MS / 1000
EXIT_S = _theme.DURATION_EXIT_MS / 1000
XFADE_OUT_S = _theme.DURATION_FAST_MS / 1000
XFADE_IN_S = 0.16
MORPH_S = _theme.DURATION_SLOW_MS / 1000
DONE_HOLD_S = 1.2
NOTICE_HOLD_S = 2.5
FPS = 60

_ease = _theme.ease_out


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# ── Pixel helpers ────────────────────────────────────────────────────────────

def premultiply(img: Image.Image) -> np.ndarray:
    """PIL image → ``(h, w, 4)`` uint8 **premultiplied BGRA** (what UpdateLayeredWindow wants)."""
    a = np.asarray(img.convert("RGBA"), dtype=np.uint16)
    alpha = a[..., 3:4]
    rgb = (a[..., :3] * alpha + 127) // 255
    out = np.empty(a.shape, dtype=np.uint8)
    out[..., 0] = rgb[..., 2]
    out[..., 1] = rgb[..., 1]
    out[..., 2] = rgb[..., 0]
    out[..., 3] = a[..., 3]
    return out


def unpremultiply(bgra: np.ndarray) -> np.ndarray:
    """Premultiplied BGRA uint8 → straight RGBA uint8."""
    f = bgra.astype(np.float32)
    a = f[..., 3:4]
    safe = np.where(a > 0, a, 1.0)
    rgb = np.clip(f[..., [2, 1, 0]] * 255.0 / safe + 0.5, 0, 255)
    rgb = np.where(a > 0, rgb, 0)
    return np.concatenate([rgb, f[..., 3:4]], axis=-1).astype(np.uint8)


def frame_to_image(bgra: np.ndarray) -> Image.Image:
    """Premultiplied BGRA frame → PIL RGBA image (for previews / tests)."""
    return Image.fromarray(unpremultiply(bgra), "RGBA")


def _premul_color(rgba: Sequence[int], alpha: float = 1.0) -> np.ndarray:
    """(r,g,b,a 0-255) → float32 premultiplied (b, g, r, a) in 0..1."""
    a = (rgba[3] / 255.0) * alpha
    return np.array([rgba[2] / 255.0 * a, rgba[1] / 255.0 * a, rgba[0] / 255.0 * a, a], dtype=np.float32)


def _stadium(cw: int, ch: int, x0: float, y0: float, w: float, h: float) -> np.ndarray:
    """Antialiased coverage of a horizontal pill (stadium) via its signed distance."""
    ys = (np.arange(ch, dtype=np.float32) + 0.5)[:, None]
    xs = (np.arange(cw, dtype=np.float32) + 0.5)[None, :]
    r = h / 2.0
    qx = np.maximum(np.abs(xs - (x0 + w / 2.0)) - (w / 2.0 - r), 0.0)
    qy = ys - (y0 + h / 2.0)
    d = np.sqrt(qx * qx + qy * qy) - r
    return np.clip(0.5 - d, 0.0, 1.0)


def _blend_mask(buf: np.ndarray, mask: np.ndarray, x: int, y: int, color: np.ndarray) -> None:
    """Composite ``color`` (premultiplied float4) through ``mask`` at (x, y) onto ``buf``, clipped."""
    h, w = mask.shape
    bh, bw = buf.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, bw), min(y + h, bh)
    if x0 >= x1 or y0 >= y1:
        return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    region = buf[y0:y1, x0:x1]
    region *= 1.0 - m * color[3]
    region += m * color


def _blend_premul(buf: np.ndarray, src: np.ndarray, x: int, y: int, alpha: float) -> None:
    """Composite a premultiplied float4 sprite at (x, y), scaled by ``alpha``, clipped."""
    h, w = src.shape[:2]
    bh, bw = buf.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, bw), min(y + h, bh)
    if x0 >= x1 or y0 >= y1:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    if alpha < 1.0:
        s = s * alpha
    region = buf[y0:y1, x0:x1]
    region *= 1.0 - s[..., 3:4]
    region += s


# ── Renderer ─────────────────────────────────────────────────────────────────

class PillRenderer:
    """Renders the pill + content for one palette at one DPI scale.

    Draw ops are tuples in pill-local coordinates (x from the pill's left edge,
    y relative to the pill's vertical center):

    ``("dot", cx, radius, rgba, alpha)``
    ``("bars", x, heights[N], mix[N] | None, rgba_a, rgba_b, alpha)``
    ``("text", x, string, font, rgba, alpha)``      font: "text" | "strong" | "hint"
    ``("timer", x, "mm:ss", font, rgba, alpha)``    tabular digit cells
    ``("sprite", name, cx, alpha)``                 name: "check" | "error" | "info"
    ``("spinner", cx, angle_rad, rgba, alpha)``
    """

    def __init__(self, theme: str | dict = "dark", scale: float = 1.0) -> None:
        self.palette: dict = theme if isinstance(theme, dict) else _theme.resolve(theme)
        self.mode: str = self.palette.get("mode", "dark")
        self.scale = s = max(0.5, min(float(scale), 4.0))
        mat = _theme.PILL[self.mode]
        self._surface_alpha = mat["surface_alpha"]
        self._shadows = [(dy * s, sig * s, a) for dy, sig, a in mat["shadows"]]
        self._gamma = mat["text_gamma"]

        self.h = max(16, int(round(HEIGHT * s)))
        reach = max(3.0 * sig for _, sig, _ in self._shadows)
        self.mx = int(math.ceil(reach + 1))
        self.mt = int(math.ceil(max(3.0 * sig - dy for dy, sig, _ in self._shadows) + 1))
        self.mb = int(math.ceil(max(3.0 * sig + dy for dy, sig, _ in self._shadows) + 1))
        self.hair = max(1.0, float(round(s)))

        # Bias rounding toward thinner bars / wider gaps so fractional scales stay airy.
        self.bar_w = max(2, int(round(BAR_W * s - 0.4)))
        self.bar_gap = max(2, int(round(BAR_GAP * s + 0.4)))
        self.pitch = self.bar_w + self.bar_gap
        self.bar_min = float(self.bar_w)
        self.bar_max = float(max(self.bar_w + 2, round(BAR_MAX * s)))
        self.bars_width = N_BARS * self.pitch - self.bar_gap
        # odd-width bars/dots sit on a pixel center, even ones on a pixel edge → crisp minimum dots
        self.bar_cy = self.h / 2.0 if self.bar_w % 2 == 0 else math.floor(self.h / 2.0) + 0.5

        self.fonts = {
            "text": _theme.load_font(TEXT_PX * s, 400),
            "strong": _theme.load_font(TEXT_PX * s, 600),
            "hint": _theme.load_font(HINT_PX * s, 400),
        }
        self._cap = {}
        for k, f in self.fonts.items():
            try:
                self._cap[k] = -f.getbbox("H", anchor="ls")[1]
            except Exception:
                self._cap[k] = int(TEXT_PX * s * 0.7)
        self._digit_cell = {k: max(f.getlength(d) for d in "0123456789") for k, f in self.fonts.items()}

        self.colors = {k: v for k, v in self.palette.items() if isinstance(v, tuple)}
        self._text_cache: dict[tuple[str, str], tuple[np.ndarray, int, int]] = {}
        self._measure_cache: dict[tuple[str, str], float] = {}
        self._sprites: dict[str, np.ndarray] = {}
        self._base_cache: "collections.OrderedDict[int, tuple[np.ndarray, np.ndarray]]" = collections.OrderedDict()

        max_sig = max(sig for _, sig, _ in self._shadows)
        self._wb = self.h + 2 * int(math.ceil(3 * max_sig)) + 3     # base width with a uniform middle column
        base, cov = self._build_base(self._wb)
        c = self.mx + self._wb // 2
        self._slices = (base[:, :c], base[:, c:c + 1], base[:, c + 1:], cov[:, :c], cov[:, c:c + 1], cov[:, c + 1:])
        self.min_width = max(int(round(MIN_WIDTH * s)), self.h)

    # -- geometry ----------------------------------------------------------

    def canvas_size(self, width: float) -> tuple[int, int]:
        wi = self._wi(width)
        return wi + 2 * self.mx, self.h + self.mt + self.mb

    def _wi(self, width: float) -> int:
        return max(self.h, int(round(width)))

    # -- base layer (shadow + glass surface + hairline) ---------------------

    def _build_base(self, wi: int) -> tuple[np.ndarray, np.ndarray]:
        cw, ch = wi + 2 * self.mx, self.h + self.mt + self.mb
        x0, y0 = float(self.mx), float(self.mt)
        cov = _stadium(cw, ch, x0, y0, wi, self.h)
        hw = self.hair
        inner = _stadium(cw, ch, x0 + hw, y0 + hw, wi - 2 * hw, self.h - 2 * hw)
        ring = np.clip(cov - inner, 0.0, 1.0)

        keep = np.ones((ch, cw), np.float32)
        for dy, sig, a in self._shadows:
            m = _stadium(cw, ch, x0, y0 + dy, wi, self.h)
            img = Image.fromarray((m * 255 + 0.5).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(sig))
            keep *= 1.0 - np.asarray(img, np.float32) * (a / 255.0)
        shadow = (1.0 - keep) * (1.0 - cov)          # shadow only outside the glass

        out = np.zeros((ch, cw, 4), np.float32)
        surf = _premul_color(self.colors["surface"], self._surface_alpha)
        out += cov[..., None] * surf
        border = _premul_color(self.colors["border"])
        rb = ring[..., None]
        out *= 1.0 - rb * border[3]
        out += rb * border
        out[..., 3] += shadow * (1.0 - out[..., 3])
        return out, cov

    def _base_for(self, wi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hit = self._base_cache.get(wi)
        if hit is not None:
            self._base_cache.move_to_end(wi)
            return hit
        if wi >= self._wb:
            n = wi - self._wb + 1
            lb, mb, rb, lc, mc, rc = self._slices
            base = np.concatenate([lb, np.repeat(mb, n, axis=1), rb], axis=1)
            cov = np.concatenate([lc, np.repeat(mc, n, axis=1), rc], axis=1)
        else:
            base, cov = self._build_base(wi)
        entry = (base, cov, (base * 255.0 + 0.5).astype(np.uint8))
        self._base_cache[wi] = entry
        if len(self._base_cache) > 12:
            self._base_cache.popitem(last=False)
        return entry

    # -- text ---------------------------------------------------------------

    def measure(self, text: str, font: str = "text") -> float:
        if not text:
            return 0.0
        key = (text, font)
        w = self._measure_cache.get(key)
        if w is None:
            if len(self._measure_cache) > 1024:
                self._measure_cache.clear()
            w = self._measure_cache[key] = float(self.fonts[font].getlength(text))
        return w

    def timer_width(self, text: str, font: str = "strong") -> float:
        cell = self._digit_cell[font]
        return sum(cell if ch.isdigit() else self.measure(ch, font) for ch in text)

    def fit_text(self, text: str, font: str = "text", max_chars: int = DONE_MAX_CHARS,
                 max_width: float | None = None) -> str:
        """Collapse whitespace and truncate with an ellipsis by characters and pixel width."""
        text = " ".join(str(text).split())
        if max_width is None:
            max_width = MAX_TEXT_W * self.scale
        if len(text) > max_chars:
            text = text[:max_chars - 1].rstrip(" ,.;:-") + "…"
        while len(text) > 1 and self.measure(text, font) > max_width:
            text = text[:-2].rstrip(" ,.;:-") + "…"
        return text

    def _text_mask(self, text: str, font: str) -> tuple[np.ndarray, int, int]:
        key = (text, font)
        hit = self._text_cache.get(key)
        if hit is not None:
            return hit
        f = self.fonts[font]
        l, t, r, b = f.getbbox(text, anchor="ls")
        w, h = max(1, r - l), max(1, b - t)
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).text((-l, -t), text, font=f, fill=255, anchor="ls")
        m = np.asarray(img, np.float32) / 255.0
        if self._gamma != 1.0:
            m = np.power(m, self._gamma, dtype=np.float32)
        if len(self._text_cache) > 512:
            self._text_cache.clear()
        self._text_cache[key] = (m, l, t)
        return m, l, t

    def baseline(self, font: str) -> float:
        """Pill-local baseline y that optically centers cap height."""
        return self.h / 2.0 + self._cap[font] / 2.0

    # -- sprites --------------------------------------------------------------

    def _sprite(self, name: str) -> np.ndarray:
        hit = self._sprites.get(name)
        if hit is not None:
            return hit
        s = self.scale
        d = int(round(ICON_D * s))
        d += d % 2
        ss = 4
        D = d * ss
        k = D / 20.0                       # authored on a 20-unit grid
        img = Image.new("RGBA", (D, D), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        tint_a = 0.16 if self.mode == "dark" else 0.10
        color = {"check": "success", "error": "danger", "info": "text_muted"}[name]
        c = self.colors[color]
        dr.ellipse([0, 0, D - 1, D - 1], fill=c[:3] + (int(255 * tint_a),))
        sw = 1.9 * k

        def cap(x: float, y: float, r: float) -> None:
            dr.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=c[:3] + (255,))

        if name == "check":
            pts = [(6.3, 10.3), (8.8, 12.8), (13.8, 7.6)]
            dr.line([(x * k, y * k) for x, y in pts], fill=c[:3] + (255,), width=int(round(sw)), joint="curve")
            for x, y in (pts[0], pts[-1]):
                cap(x, y, sw / 2)
        elif name == "error":
            dr.line([(10 * k, 5.6 * k), (10 * k, 11.0 * k)], fill=c[:3] + (255,), width=int(round(sw)))
            cap(10, 5.6, sw / 2)
            cap(10, 11.0, sw / 2)
            cap(10, 14.2, sw * 0.62)
        else:  # info
            fg = self.colors["text"]
            cap_c = fg[:3] + (255,)
            dr.line([(10 * k, 9.2 * k), (10 * k, 14.2 * k)], fill=cap_c, width=int(round(sw)))
            for y in (9.2, 14.2):
                dr.ellipse([10 * k - sw / 2, y * k - sw / 2, 10 * k + sw / 2, y * k + sw / 2], fill=cap_c)
            dr.ellipse([10 * k - sw * 0.62, 5.9 * k - sw * 0.62, 10 * k + sw * 0.62, 5.9 * k + sw * 0.62], fill=cap_c)
        img = img.resize((d, d), Image.LANCZOS)
        arr = premultiply(img).astype(np.float32) / 255.0
        self._sprites[name] = arr
        return arr

    # -- frame ----------------------------------------------------------------

    def render(self, width: float, ops: Sequence[tuple] = (), opacity: float = 1.0) -> np.ndarray:
        """Render one frame → ``(h, w, 4)`` uint8 premultiplied BGRA (canvas incl. shadow margins)."""
        wi = self._wi(width)
        base, cov, base_u8 = self._base_for(wi)
        ph = self.h
        content = np.zeros((ph, wi, 4), np.float32)
        for op in ops:
            try:
                getattr(self, "_op_" + op[0])(content, *op[1:])
            except Exception:
                log.exception("overlay: draw op %r failed", op[0])
        y0, x0 = self.mt, self.mx
        content *= cov[y0:y0 + ph, x0:x0 + wi, None]             # clip content to the glass
        region = base[y0:y0 + ph, x0:x0 + wi] * (1.0 - content[..., 3:4])
        region += content
        region *= 255.0
        region += 0.5
        out = base_u8.copy()                                      # shadow margins: straight from cache
        out[y0:y0 + ph, x0:x0 + wi] = region.astype(np.uint8)
        opacity = min(1.0, max(0.0, float(opacity)))
        if opacity < 1.0:                                         # premultiplied → scale all 4 channels
            out = ((out.astype(np.uint16) * int(round(opacity * 256))) >> 8).astype(np.uint8)
        return out

    def render_image(self, width: float, ops: Sequence[tuple] = (), opacity: float = 1.0) -> Image.Image:
        return frame_to_image(self.render(width, ops, opacity))

    # -- ops ------------------------------------------------------------------

    def _op_dot(self, buf, cx, radius, rgba, alpha) -> None:
        if alpha <= 0.002 or radius <= 0:
            return
        cy = self.h / 2.0
        r = radius
        xa, xb = int(math.floor(cx - r - 1)), int(math.ceil(cx + r + 1))
        ya, yb = int(math.floor(cy - r - 1)), int(math.ceil(cy + r + 1))
        xs = (np.arange(xa, xb, dtype=np.float32) + 0.5)[None, :]
        ys = (np.arange(ya, yb, dtype=np.float32) + 0.5)[:, None]
        d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) - r
        _blend_mask(buf, np.clip(0.5 - d, 0.0, 1.0), xa, ya, _premul_color(rgba, alpha))

    def _op_bars(self, buf, x, heights, mix, rgba_a, rgba_b, alpha) -> None:
        if alpha <= 0.002:
            return
        heights = np.maximum(np.asarray(heights, np.float32), self.bar_min)
        n = len(heights)
        x0 = int(round(x))
        bw, pitch = self.bar_w, self.pitch
        total = n * pitch - self.bar_gap
        cy = self.bar_cy
        half = float(heights.max()) / 2.0 + 1.0
        ph, pw = buf.shape[:2]
        ya, yb = max(0, int(math.floor(cy - half))), min(ph, int(math.ceil(cy + half)))
        xa, xb = max(0, x0), min(pw, x0 + total)
        if xa >= xb or ya >= yb:
            return
        xs = np.arange(xa, xb, dtype=np.float32) + 0.5
        k = np.clip(((xs - x0) // pitch).astype(np.int32), 0, n - 1)
        dx = np.abs(xs - (x0 + k * pitch + bw / 2.0))
        halflen = (np.maximum(heights - bw, 0.0) / 2.0)[k]
        ys = np.arange(ya, yb, dtype=np.float32) + 0.5
        dy = np.maximum(np.abs(ys[:, None] - cy) - halflen[None, :], 0.0)
        cov = np.clip(bw / 2.0 + 0.5 - np.sqrt(dx[None, :] ** 2 + dy * dy), 0.0, 1.0) * alpha
        ca = _premul_color(rgba_a)
        if mix is None:
            col = np.broadcast_to(ca, (len(xs), 4))
        else:
            cb = _premul_color(rgba_b)
            mk = np.clip(np.asarray(mix, np.float32), 0.0, 1.0)[k][:, None]
            col = ca + (cb - ca) * mk
        region = buf[ya:yb, xa:xb]
        region *= 1.0 - cov[..., None] * col[None, :, 3:4]
        region += cov[..., None] * col[None, :, :]

    def _op_text(self, buf, x, text, font, rgba, alpha) -> None:
        if not text or alpha <= 0.002:
            return
        m, l, t = self._text_mask(text, font)
        bx, by = int(round(x)), int(round(self.baseline(font)))
        _blend_mask(buf, m, bx + l, by + t, _premul_color(rgba, alpha))

    def _op_timer(self, buf, x, text, font, rgba, alpha) -> None:
        if not text or alpha <= 0.002:
            return
        cell = self._digit_cell[font]
        color = _premul_color(rgba, alpha)
        by = int(round(self.baseline(font)))
        cx = float(x)
        for ch in text:
            adv = cell if ch.isdigit() else self.measure(ch, font)
            m, l, t = self._text_mask(ch, font)
            off = (cell - self.measure(ch, font)) / 2.0 if ch.isdigit() else 0.0
            _blend_mask(buf, m, int(round(cx + off)) + l, by + t, color)
            cx += adv

    def _op_sprite(self, buf, name, cx, alpha) -> None:
        if alpha <= 0.002:
            return
        spr = self._sprite(name)
        d = spr.shape[0]
        _blend_premul(buf, spr, int(round(cx - d / 2.0)), int(round(self.h / 2.0 - d / 2.0)), alpha)

    def _op_spinner(self, buf, cx, angle, rgba, alpha) -> None:
        if alpha <= 0.002:
            return
        s = self.scale
        R, w = SPINNER_R * s, max(1.5, 2.0 * s)
        sweep = math.pi * 0.62
        cy = self.h / 2.0
        ext = R + w
        xa, xb = int(math.floor(cx - ext)), int(math.ceil(cx + ext))
        ya, yb = int(math.floor(cy - ext)), int(math.ceil(cy + ext))
        px = (np.arange(xa, xb, dtype=np.float32) + 0.5)[None, :] - cx
        py = (np.arange(ya, yb, dtype=np.float32) + 0.5)[:, None] - cy
        dist = np.sqrt(px * px + py * py)
        d_ring = np.abs(dist - R) - w / 2.0
        rel = np.mod(np.arctan2(py, px) - angle, 2 * math.pi)
        e0 = (R * math.cos(angle), R * math.sin(angle))
        e1 = (R * math.cos(angle + sweep), R * math.sin(angle + sweep))
        d_end = np.minimum(np.hypot(px - e0[0], py - e0[1]), np.hypot(px - e1[0], py - e1[1])) - w / 2.0
        d = np.where(rel <= sweep, d_ring, d_end)
        track = np.clip(0.5 - d_ring, 0.0, 1.0) * 0.18
        arc = np.clip(0.5 - d, 0.0, 1.0)
        _blend_mask(buf, np.maximum(track, arc), xa, ya, _premul_color(rgba, alpha))


# ── Animation ────────────────────────────────────────────────────────────────

class _Tween:
    __slots__ = ("v0", "v1", "t0", "dur", "ease")

    def __init__(self, value: float = 0.0) -> None:
        self.v0 = self.v1 = float(value)
        self.t0 = 0.0
        self.dur = 0.0
        self.ease = _ease

    def set(self, value: float) -> "_Tween":
        self.v0 = self.v1 = float(value)
        self.dur = 0.0
        return self

    def to(self, target: float, now: float, dur: float, delay: float = 0.0, ease=None) -> "_Tween":
        self.v0 = self.value(now)
        self.v1 = float(target)
        self.t0 = now + delay
        self.dur = max(0.0, dur)
        self.ease = ease or _ease
        return self

    def value(self, now: float) -> float:
        if self.dur <= 0.0 or now >= self.t0 + self.dur:
            return self.v1
        if now <= self.t0:
            return self.v0
        return self.v0 + (self.v1 - self.v0) * self.ease((now - self.t0) / self.dur)

    def active(self, now: float) -> bool:
        return self.dur > 0.0 and now < self.t0 + self.dur


class _Spring:
    """Lightly-underdamped spring for the pill width (settles in ~220 ms)."""

    def __init__(self, omega: float = 24.0, zeta: float = 0.86) -> None:
        self.x = self.v = self.target = 0.0
        self.omega, self.zeta = omega, zeta

    def snap(self, x: float) -> None:
        self.x = self.target = float(x)
        self.v = 0.0

    def step(self, dt: float) -> None:
        w, z = self.omega, self.zeta
        while dt > 1e-6:
            h = min(dt, 1 / 240)
            a = -w * w * (self.x - self.target) - 2 * z * w * self.v
            self.v += a * h
            self.x += self.v * h
            dt -= h
        if abs(self.x - self.target) < 0.3 and abs(self.v) < 3.0:
            self.snap(self.target)

    @property
    def settled(self) -> bool:
        return self.x == self.target and self.v == 0.0


@dataclass
class _Layer:
    kind: str                     # "live" | "done" | "error" | "message"
    born: float
    text: str = ""
    hint: str = ""
    alpha: _Tween = field(default_factory=lambda: _Tween(1.0))
    morph: _Tween = field(default_factory=lambda: _Tween(0.0))   # live: 0 recording → 1 transcribing
    started: float = 0.0
    frozen: float | None = None
    spinner: bool = False

    def elapsed(self, now: float) -> float:
        return self.frozen if self.frozen is not None else max(0.0, now - self.started)


def format_hint(hint: str) -> str:
    """``"ctrl+alt+space"`` → ``"Ctrl + Alt + Space"``; free text is returned unchanged."""
    hint = (hint or "").strip()
    if not hint or " " in hint:
        return hint
    names = {"ctrl": "Ctrl", "control": "Ctrl", "alt": "Alt", "shift": "Shift", "win": "Win",
             "windows": "Win", "cmd": "Win", "space": "Space", "enter": "Enter", "esc": "Esc",
             "tab": "Tab", "caps lock": "Caps Lock", "right ctrl": "Right Ctrl"}
    parts = [p for p in hint.split("+") if p]
    return " + ".join(names.get(p.lower(), p.upper() if len(p) == 1 else p.title()) for p in parts)


def format_elapsed(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


class OverlayAnimator:
    """State machine + motion for the pill. Pure Python; time is passed in (seconds)."""

    def __init__(self, renderer: PillRenderer, reduced_motion: bool = False) -> None:
        self.r = renderer
        self.reduced = reduced_motion
        self.layers: list[_Layer] = []
        self.visible = False
        self.opacity = _Tween(0.0)
        self.slide = _Tween(0.0)
        self.width = _Spring()
        self.hide_at: float | None = None
        self.fresh = False               # set when a show starts from fully hidden (re-anchor the window)
        self._last: float | None = None
        self._inp = 0.0
        self._env = 0.0
        self._ring: collections.deque[float] = collections.deque([0.0] * (N_BARS // 2 + 2), maxlen=N_BARS // 2 + 2)
        self._acc = 0.0
        self._heights = np.full(N_BARS, renderer.bar_min, np.float32)
        self._mix = np.zeros(N_BARS, np.float32)
        self._t = 0.0
        j = np.arange(N_BARS, dtype=np.float32)
        self._dist = np.abs(j - (N_BARS - 1) / 2.0)                   # 0.5 … 11.5 from the center
        self._age = np.floor(self._dist).astype(np.int32)             # mirrored: newest at the center
        vary = np.array([1.0, .74, .90, .62, .85, .70, .95, .66, .82, .74, .90, .68], np.float32)
        self._weight = (0.26 + 0.74 * np.exp(-(self._dist / 7.0) ** 2)) * vary[self._age % len(vary)]
        self._pos = j / (N_BARS - 1)

    # -- configuration ------------------------------------------------------

    def set_renderer(self, renderer: PillRenderer) -> None:
        if renderer is self.r:
            return
        k = renderer.scale / self.r.scale
        self._heights = np.maximum(self._heights * k, renderer.bar_min)
        self.width.x *= k
        self.width.v *= k
        self.width.target *= k
        self.slide.v0 *= k
        self.slide.v1 *= k
        self.r = renderer

    # -- queries ---------------------------------------------------------------

    def is_hidden(self, now: float) -> bool:
        return not self.visible and self.opacity.value(now) <= 0.0

    @property
    def top(self) -> _Layer | None:
        return self.layers[-1] if self.layers else None

    # -- commands --------------------------------------------------------------

    def _appear(self, now: float) -> bool:
        """Make the pill visible. Returns True if this is a fresh appearance."""
        fresh = self.is_hidden(now)
        self.visible = True
        if fresh:
            self.layers.clear()
            self.opacity.set(0.0).to(1.0, now, ENTER_S)
            if self.reduced:
                self.slide.set(0.0)
            else:
                self.slide.set(SLIDE_IN * self.r.scale).to(0.0, now, ENTER_S)
            self.fresh = True
            self._last = now
        else:
            if self.opacity.v1 < 1.0:              # interrupted exit → fade back, no slide
                self.opacity.to(1.0, now, ENTER_S * (1.0 - self.opacity.value(now)))
                self.slide.to(0.0, now, ENTER_S)
        return fresh

    def _push(self, now: float, layer: _Layer, fresh: bool) -> None:
        if fresh:
            layer.alpha.set(1.0)
            self.layers = [layer]
            target = self._layout_width(layer, morph_target=True)
            self.width.snap(target - (0 if self.reduced else ENTER_GROW * self.r.scale))
            self.width.target = target
        else:
            for old in self.layers:
                old.alpha.to(0.0, now, XFADE_OUT_S)
            layer.alpha.set(0.0).to(1.0, now, XFADE_IN_S, delay=0.03)
            self.layers.append(layer)

    def _reset_levels(self) -> None:
        self._inp = self._env = self._acc = 0.0
        for i in range(len(self._ring)):
            self._ring[i] = 0.0

    def show_recording(self, now: float, hint: str = "") -> None:
        hint = format_hint(hint)
        top = self.top
        if (top is not None and top.kind == "live" and top.morph.v1 == 0.0
                and top.alpha.v1 == 1.0 and self.visible):
            top.hint = hint                      # already recording: just refresh the hint
            return
        fresh = self._appear(now)
        self._reset_levels()
        if fresh:
            self._heights[:] = self.r.bar_min
        self._push(now, _Layer("live", now, hint=hint, started=now), fresh)
        self.hide_at = None

    def show_transcribing(self, now: float) -> None:
        top = self.top
        if top is not None and top.kind == "live" and top.alpha.v1 == 1.0 and self.visible:
            if top.morph.v1 != 1.0:
                top.frozen = top.elapsed(now)
                top.morph.to(1.0, now, MORPH_S)
            self.hide_at = None
            return
        fresh = self._appear(now)
        layer = _Layer("live", now, started=now)
        layer.morph.set(1.0)
        layer.frozen = 0.0
        self._push(now, layer, fresh)
        self.hide_at = None

    def _notice(self, now: float, kind: str, text: str, hold: float) -> None:
        fresh = self._appear(now)
        text = self.r.fit_text(text)
        spinner = kind == "message" and text.rstrip().endswith(("…", "..."))
        self._push(now, _Layer(kind, now, text=text, spinner=spinner), fresh)
        self.hide_at = now + hold + (ENTER_S if fresh else XFADE_IN_S)

    def show_done(self, now: float, text: str) -> None:
        self._notice(now, "done", text, DONE_HOLD_S)

    def show_error(self, now: float, message: str) -> None:
        self._notice(now, "error", message, NOTICE_HOLD_S)

    def show_message(self, now: float, message: str) -> None:
        self._notice(now, "message", message, NOTICE_HOLD_S)

    def hide(self, now: float) -> None:
        self.hide_at = None
        if not self.visible:
            return
        self.visible = False
        self.opacity.to(0.0, now, EXIT_S)
        self.slide.to(0.0 if self.reduced else SLIDE_OUT * self.r.scale, now, EXIT_S)

    def feed_levels(self, values: Sequence[float]) -> None:
        """New mic levels since the last frame (any count, 0..1)."""
        if values:
            v = max(values)
            self._inp = 0.0 if not (v == v) else min(1.0, max(0.0, float(v)))   # NaN-safe

    # -- per frame ---------------------------------------------------------------

    def tick(self, now: float) -> bool:
        """Advance animations to ``now``. Returns True while anything is still moving."""
        dt = 0.0 if self._last is None else min(0.1, max(0.0, now - self._last))
        self._last = now
        self._t += dt
        if self.hide_at is not None and now >= self.hide_at:
            self.hide(now)
        if self.is_hidden(now):
            self.layers.clear()
            self.width.snap(self.width.target)
            return False

        self.layers = [L for L in self.layers if L.alpha.v1 > 0.0 or L.alpha.active(now)] or self.layers[-1:]
        live = next((L for L in self.layers if L.kind == "live"), None)
        if live is not None:
            self._update_bars(now, dt, live)
        top = self.top
        if top is not None:
            self.width.target = self._layout_width(top, morph_target=True)
        self.width.step(dt)

        moving = (self.opacity.active(now) or self.slide.active(now) or not self.width.settled
                  or any(L.alpha.active(now) or L.morph.active(now) for L in self.layers))
        continuous = any(L.kind == "live" or L.spinner for L in self.layers)
        return moving or continuous

    def _update_bars(self, now: float, dt: float, live: _Layer) -> None:
        r = self.r
        rate = 45.0 if self._inp > self._env else 16.0
        self._env += (self._inp - self._env) * (1.0 - math.exp(-dt * rate))
        self._acc += dt
        step = 1.0 / 30.0
        while self._acc >= step:
            self._ring.append(self._env)
            self._acc -= step
        phase = self._acc / step
        ring = list(self._ring)
        newer = np.array([self._env] + ring[::-1][:-1], np.float32)    # value each age slot moves toward
        older = np.array(ring[::-1], np.float32)
        vals = older[self._age] + (newer[self._age] - older[self._age]) * phase
        span = r.bar_max - r.bar_min
        rec = r.bar_min + span * np.clip(np.power(np.maximum(vals, 0.0), 1.15) * self._weight * 1.2, 0.0, 1.0)

        m = live.morph.value(now)
        if m > 0.0:
            period = 1.5
            p = -0.25 + 1.5 * _smoothstep((self._t % period) / period)
            bump = np.exp(-((self._pos - p) / 0.13) ** 2).astype(np.float32)
            trn = r.bar_min + (5.0 * r.scale) * bump
            target = rec + (trn - rec) * m
            self._mix = bump * m
        else:
            target = rec
            self._mix[:] = 0.0
        up = target > self._heights
        k = np.where(up, 1.0 - math.exp(-dt * 30.0), 1.0 - math.exp(-dt * 13.0)).astype(np.float32)
        self._heights += (target - self._heights) * k

    # -- layout / scene -----------------------------------------------------------

    def _live_geometry(self, layer: _Layer, now: float | None = None) -> dict:
        r, s = self.r, self.r.scale
        lead = LEAD_CX * s
        bars_x = round(lead + DOT_R * s + GAP_LEAD * s)
        text_x = bars_x + r.bars_width + GAP * s
        timer = format_elapsed(layer.elapsed(now) if now is not None else 0.0)
        timer_w = r.timer_width("00:00" if len(timer) == 5 else timer)
        hint_x = text_x + timer_w + GAP_ICON * s
        rec_w = (hint_x + r.measure(layer.hint, "hint") if layer.hint else text_x + timer_w) + PAD_END * s
        trn_w = text_x + r.measure("Transcribing", "text") + PAD_END * s
        return {"lead": lead, "bars_x": bars_x, "text_x": text_x, "hint_x": hint_x,
                "timer": timer, "rec_w": rec_w, "trn_w": trn_w}

    def _layout_width(self, layer: _Layer, morph_target: bool = False) -> float:
        r, s = self.r, self.r.scale
        if layer.kind == "live":
            g = self._live_geometry(layer)
            m = layer.morph.v1 if morph_target else layer.morph.value(self._last or 0.0)
            w = g["rec_w"] + (g["trn_w"] - g["rec_w"]) * m
        else:
            text_x = LEAD_CX * s + ICON_D * s / 2 + GAP_ICON * s
            w = text_x + r.measure(layer.text, "text") + PAD_END * s
        return float(max(r.min_width, math.ceil(w)))

    def scene(self, now: float) -> tuple[float, float, float, list[tuple]]:
        """``(pill_width, opacity, slide_offset_px, ops)`` for the current time."""
        r, s, c = self.r, self.r.scale, self.r.colors
        ops: list[tuple] = []
        for L in self.layers:
            a = L.alpha.value(now)
            if a <= 0.0:
                continue
            if L.kind == "live":
                g = self._live_geometry(L, now)
                m = L.morph.value(now)
                pulse = 0.5 + 0.5 * math.cos(2 * math.pi * max(0.0, now - L.started) / 1.6)
                dot_rgba = _theme.mix(c["recording"], c["accent"], m)
                dot_a = 0.78 + 0.22 * pulse
                dot_r = DOT_R * s * ((0.84 + 0.16 * pulse) * (1 - m) + m)
                ops.append(("dot", g["lead"], dot_r, dot_rgba, a * dot_a))
                bar_rgba = _theme.mix(c["text"], c["text_muted"], m * 0.6)
                ops.append(("bars", g["bars_x"], self._heights.copy(), self._mix.copy(),
                            bar_rgba, c["accent"], a))
                out_a = 1.0 - _smoothstep(m / 0.45)              # timer/hint leave first …
                in_a = _smoothstep((m - 0.35) / 0.65)           # … then the label arrives
                if out_a > 0.0:
                    ops.append(("timer", g["text_x"], g["timer"], "strong", c["text"], a * out_a))
                    if L.hint:
                        ops.append(("text", g["hint_x"], L.hint, "hint", c["text_muted"], a * out_a * 0.8))
                if in_a > 0.0:
                    ops.append(("text", g["text_x"] + (1 - in_a) * 4 * s, "Transcribing", "text",
                                c["text"], a * in_a))
            else:
                icon_cx = LEAD_CX * s
                if L.kind == "message" and L.spinner:
                    ops.append(("spinner", icon_cx, (now - L.born) * 2 * math.pi * 1.1 - math.pi / 2,
                                c["accent"], a))
                else:
                    ops.append(("sprite", {"done": "check", "error": "error", "message": "info"}[L.kind],
                                icon_cx, a))
                text_x = icon_cx + ICON_D * s / 2 + GAP_ICON * s
                ops.append(("text", text_x, L.text, "text", c["text"], a))
        op = self.opacity.value(now)
        return self.width.x, op, self.slide.value(now), ops

    def render(self, now: float) -> np.ndarray:
        w, op, _, ops = self.scene(now)
        return self.r.render(w, ops, op)


# ── Win32 plumbing ───────────────────────────────────────────────────────────

_WIN = sys.platform == "win32"

if _WIN:
    from ctypes import wintypes as W

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, W.HWND, W.UINT, W.WPARAM, W.LPARAM)

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [("cbSize", W.UINT), ("style", W.UINT), ("lpfnWndProc", WNDPROC),
                    ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                    ("hInstance", W.HINSTANCE), ("hIcon", W.HICON), ("hCursor", W.HANDLE),
                    ("hbrBackground", W.HBRUSH), ("lpszMenuName", W.LPCWSTR),
                    ("lpszClassName", W.LPCWSTR), ("hIconSm", W.HICON)]

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [("BlendOp", W.BYTE), ("BlendFlags", W.BYTE),
                    ("SourceConstantAlpha", W.BYTE), ("AlphaFormat", W.BYTE)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", W.DWORD), ("biWidth", W.LONG), ("biHeight", W.LONG),
                    ("biPlanes", W.WORD), ("biBitCount", W.WORD), ("biCompression", W.DWORD),
                    ("biSizeImage", W.DWORD), ("biXPelsPerMeter", W.LONG), ("biYPelsPerMeter", W.LONG),
                    ("biClrUsed", W.DWORD), ("biClrImportant", W.DWORD)]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", W.DWORD * 3)]

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", W.DWORD), ("rcMonitor", W.RECT), ("rcWork", W.RECT), ("dwFlags", W.DWORD)]

    # Private DLL instances so our argtypes never clash with other modules' use of ctypes.windll.
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        _shcore = ctypes.WinDLL("shcore")
    except OSError:
        _shcore = None
    try:
        _winmm = ctypes.WinDLL("winmm")
    except OSError:
        _winmm = None

    def _sig(dll, name, restype, *argtypes):
        try:
            fn = getattr(dll, name)
        except AttributeError:
            return None
        fn.restype = restype
        fn.argtypes = list(argtypes)
        return fn

    _DefWindowProcW = _sig(_user32, "DefWindowProcW", LRESULT, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
    _RegisterClassExW = _sig(_user32, "RegisterClassExW", W.ATOM, ctypes.POINTER(WNDCLASSEXW))
    _UnregisterClassW = _sig(_user32, "UnregisterClassW", W.BOOL, W.LPCWSTR, W.HINSTANCE)
    _CreateWindowExW = _sig(_user32, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID)
    _DestroyWindow = _sig(_user32, "DestroyWindow", W.BOOL, W.HWND)
    _ShowWindow = _sig(_user32, "ShowWindow", W.BOOL, W.HWND, ctypes.c_int)
    _SetWindowPos = _sig(_user32, "SetWindowPos", W.BOOL, W.HWND, W.HWND, ctypes.c_int, ctypes.c_int,
                         ctypes.c_int, ctypes.c_int, W.UINT)
    _GetWindowRect = _sig(_user32, "GetWindowRect", W.BOOL, W.HWND, ctypes.POINTER(W.RECT))
    _IsWindowVisible = _sig(_user32, "IsWindowVisible", W.BOOL, W.HWND)
    _UpdateLayeredWindow = _sig(_user32, "UpdateLayeredWindow", W.BOOL, W.HWND, W.HDC,
                                ctypes.POINTER(W.POINT), ctypes.POINTER(W.SIZE), W.HDC,
                                ctypes.POINTER(W.POINT), W.DWORD, ctypes.POINTER(BLENDFUNCTION), W.DWORD)
    _PeekMessageW = _sig(_user32, "PeekMessageW", W.BOOL, ctypes.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
    _TranslateMessage = _sig(_user32, "TranslateMessage", W.BOOL, ctypes.POINTER(W.MSG))
    _DispatchMessageW = _sig(_user32, "DispatchMessageW", LRESULT, ctypes.POINTER(W.MSG))
    _MsgWaitForMultipleObjectsEx = _sig(_user32, "MsgWaitForMultipleObjectsEx", W.DWORD, W.DWORD,
                                        ctypes.POINTER(W.HANDLE), W.DWORD, W.DWORD, W.DWORD)
    _GetCursorPos = _sig(_user32, "GetCursorPos", W.BOOL, ctypes.POINTER(W.POINT))
    _MonitorFromPoint = _sig(_user32, "MonitorFromPoint", W.HMONITOR, W.POINT, W.DWORD)
    _GetMonitorInfoW = _sig(_user32, "GetMonitorInfoW", W.BOOL, W.HMONITOR, ctypes.POINTER(MONITORINFO))
    _GetDC = _sig(_user32, "GetDC", W.HDC, W.HWND)
    _ReleaseDC = _sig(_user32, "ReleaseDC", ctypes.c_int, W.HWND, W.HDC)
    _SystemParametersInfoW = _sig(_user32, "SystemParametersInfoW", W.BOOL, W.UINT, W.UINT, W.LPVOID, W.UINT)
    _SetThreadDpiAwarenessContext = _sig(_user32, "SetThreadDpiAwarenessContext", W.HANDLE, W.HANDLE)
    _SetProcessDpiAwarenessContext = _sig(_user32, "SetProcessDpiAwarenessContext", W.BOOL, W.HANDLE)
    _GetDpiForWindow = _sig(_user32, "GetDpiForWindow", W.UINT, W.HWND)

    _CreateCompatibleDC = _sig(_gdi32, "CreateCompatibleDC", W.HDC, W.HDC)
    _DeleteDC = _sig(_gdi32, "DeleteDC", W.BOOL, W.HDC)
    _SelectObject = _sig(_gdi32, "SelectObject", W.HGDIOBJ, W.HDC, W.HGDIOBJ)
    _DeleteObject = _sig(_gdi32, "DeleteObject", W.BOOL, W.HGDIOBJ)
    _CreateDIBSection = _sig(_gdi32, "CreateDIBSection", W.HBITMAP, W.HDC, ctypes.POINTER(BITMAPINFO),
                             W.UINT, ctypes.POINTER(ctypes.c_void_p), W.HANDLE, W.DWORD)
    _GetDeviceCaps = _sig(_gdi32, "GetDeviceCaps", ctypes.c_int, W.HDC, ctypes.c_int)

    _GetModuleHandleW = _sig(_kernel32, "GetModuleHandleW", W.HMODULE, W.LPCWSTR)
    _CreateEventW = _sig(_kernel32, "CreateEventW", W.HANDLE, W.LPVOID, W.BOOL, W.BOOL, W.LPCWSTR)
    _SetEvent = _sig(_kernel32, "SetEvent", W.BOOL, W.HANDLE)
    _CloseHandle = _sig(_kernel32, "CloseHandle", W.BOOL, W.HANDLE)

    _GetDpiForMonitor = _sig(_shcore, "GetDpiForMonitor", ctypes.c_long, W.HMONITOR, ctypes.c_int,
                             ctypes.POINTER(W.UINT), ctypes.POINTER(W.UINT)) if _shcore else None
    _GetProcessDpiAwareness = _sig(_shcore, "GetProcessDpiAwareness", ctypes.c_long, W.HANDLE,
                                   ctypes.POINTER(ctypes.c_int)) if _shcore else None
    _timeBeginPeriod = _sig(_winmm, "timeBeginPeriod", W.UINT, W.UINT) if _winmm else None
    _timeEndPeriod = _sig(_winmm, "timeEndPeriod", W.UINT, W.UINT) if _winmm else None

WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE, SWP_SHOWWINDOW = 0x0001, 0x0002, 0x0010, 0x0040
HWND_TOPMOST = -1
ULW_ALPHA = 0x02
AC_SRC_OVER, AC_SRC_ALPHA = 0x00, 0x01
PM_REMOVE = 0x0001
QS_ALLINPUT = 0x04FF
MWMO_INPUTAVAILABLE = 0x0004
WM_NCHITTEST, WM_MOUSEACTIVATE, WM_SETTINGCHANGE, WM_DISPLAYCHANGE, WM_DPICHANGED = 0x84, 0x21, 0x1A, 0x7E, 0x2E0
HTTRANSPARENT = -1
MA_NOACTIVATE = 3
MONITOR_DEFAULTTONEAREST = 2
MDT_EFFECTIVE_DPI = 0
SPI_GETCLIENTAREAANIMATION = 0x1042
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
INFINITE = 0xFFFFFFFF

_process_dpi_attempted = False


def _ensure_process_dpi_awareness() -> None:
    """Best effort: opt the process into PMv2 DPI awareness only if it is still DPI-unaware."""
    global _process_dpi_attempted
    if _process_dpi_attempted or not _WIN:
        return
    _process_dpi_attempted = True
    try:
        if _GetProcessDpiAwareness is not None:
            value = ctypes.c_int(-1)
            if _GetProcessDpiAwareness(None, ctypes.byref(value)) == 0 and value.value != 0:
                return                                  # already system/per-monitor aware: leave it
        if _SetProcessDpiAwarenessContext is not None:
            _SetProcessDpiAwarenessContext(W.HANDLE(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2))
    except Exception:
        log.debug("overlay: SetProcessDpiAwarenessContext failed", exc_info=True)


def _reduced_motion() -> bool:
    if not _WIN:
        return False
    try:
        val = W.BOOL(1)
        if _SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, ctypes.byref(val), 0):
            return not bool(val.value)
    except Exception:
        pass
    return False


def _monitor_at_cursor() -> tuple[tuple[int, int, int, int], int]:
    """Work area ``(left, top, right, bottom)`` (physical px) and DPI of the monitor under the cursor."""
    pt = W.POINT()
    if not _GetCursorPos(ctypes.byref(pt)):
        pt.x = pt.y = 0
    hmon = _MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(MONITORINFO)
    work = (0, 0, 1920, 1080)
    if hmon and _GetMonitorInfoW(hmon, ctypes.byref(mi)):
        rc = mi.rcWork
        work = (rc.left, rc.top, rc.right, rc.bottom)
    dpi = 96
    try:
        if _GetDpiForMonitor is not None and hmon:
            dx, dy = W.UINT(), W.UINT()
            if _GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, ctypes.byref(dx), ctypes.byref(dy)) == 0:
                dpi = int(dx.value) or 96
        else:
            hdc = _GetDC(None)
            dpi = _GetDeviceCaps(hdc, 88) or 96           # LOGPIXELSX
            _ReleaseDC(None, hdc)
    except Exception:
        pass
    return work, dpi


class _LayeredWindow:
    """A WS_EX_LAYERED popup fed with premultiplied BGRA frames. Must live on one thread."""

    _ids = itertools.count(1)

    def __init__(self) -> None:
        self.on_settings_change = None
        self.hinst = _GetModuleHandleW(None)
        self.class_name = f"speakkkk.Overlay.{id(self):x}.{next(self._ids)}"
        self._wndproc = WNDPROC(self._proc)              # keep a reference for the window's lifetime
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = self.hinst
        wc.lpszClassName = self.class_name
        if not _RegisterClassExW(ctypes.byref(wc)):
            raise OSError(ctypes.get_last_error(), "RegisterClassExW failed")
        ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE
        self.hwnd = _CreateWindowExW(ex, self.class_name, "speakkkk", WS_POPUP,
                                     0, 0, 1, 1, None, None, self.hinst, None)
        if not self.hwnd:
            err = ctypes.get_last_error()
            _UnregisterClassW(self.class_name, self.hinst)
            raise OSError(err, "CreateWindowExW failed")
        self.screen_dc = _GetDC(None)
        self.mem_dc = _CreateCompatibleDC(self.screen_dc)
        self._bmp = None
        self._old = None
        self._cap = (0, 0)
        self._pixels: np.ndarray | None = None
        self.shown = False
        self._blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        self._msg = W.MSG()

    def _proc(self, hwnd, msg, wparam, lparam):
        try:
            if msg == WM_NCHITTEST:
                return HTTRANSPARENT
            if msg == WM_MOUSEACTIVATE:
                return MA_NOACTIVATE
            if msg in (WM_SETTINGCHANGE, WM_DISPLAYCHANGE, WM_DPICHANGED) and self.on_settings_change:
                self.on_settings_change(msg)
        except Exception:
            log.exception("overlay: wndproc error")
        return _DefWindowProcW(hwnd, msg, wparam, lparam)

    def _ensure_capacity(self, w: int, h: int) -> None:
        cw, chh = self._cap
        if w <= cw and h <= chh and self._pixels is not None:
            return
        w, h = max(w, cw, 64), max(h, chh, 64)
        w, h = (w + 63) // 64 * 64, (h + 15) // 16 * 16
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h                       # top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bits = ctypes.c_void_p()
        bmp = _CreateDIBSection(self.screen_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not bmp or not bits.value:
            raise OSError(ctypes.get_last_error(), "CreateDIBSection failed")
        old = _SelectObject(self.mem_dc, bmp)
        if self._bmp:
            _DeleteObject(self._bmp)
        else:
            self._old = old
        self._bmp = bmp
        buf = (ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)
        self._pixels = np.ctypeslib.as_array(buf).reshape(h, w, 4)
        self._cap = (w, h)

    def present(self, frame: np.ndarray, x: int, y: int) -> None:
        h, w = frame.shape[:2]
        self._ensure_capacity(w, h)
        self._pixels[:h, :w] = frame
        dst, src, size = W.POINT(int(x), int(y)), W.POINT(0, 0), W.SIZE(w, h)
        if not _UpdateLayeredWindow(self.hwnd, self.screen_dc, ctypes.byref(dst), ctypes.byref(size),
                                    self.mem_dc, ctypes.byref(src), 0, ctypes.byref(self._blend), ULW_ALPHA):
            raise OSError(ctypes.get_last_error(), "UpdateLayeredWindow failed")
        if not self.shown:
            _ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            _SetWindowPos(self.hwnd, W.HWND(HWND_TOPMOST), 0, 0, 0, 0,
                          SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
            self.shown = True

    def hide(self) -> None:
        if self.shown:
            _ShowWindow(self.hwnd, SW_HIDE)
            self.shown = False

    def pump(self) -> None:
        msg = self._msg
        while _PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            _TranslateMessage(ctypes.byref(msg))
            _DispatchMessageW(ctypes.byref(msg))

    def rect(self) -> tuple[int, int, int, int]:
        rc = W.RECT()
        _GetWindowRect(self.hwnd, ctypes.byref(rc))
        return rc.left, rc.top, rc.right, rc.bottom

    def destroy(self) -> None:
        try:
            if self.hwnd:
                _DestroyWindow(self.hwnd)
                self.hwnd = None
            self.pump()
            if self._old:
                _SelectObject(self.mem_dc, self._old)
            if self._bmp:
                _DeleteObject(self._bmp)
                self._bmp = None
            self._pixels = None
            if self.mem_dc:
                _DeleteDC(self.mem_dc)
                self.mem_dc = None
            if self.screen_dc:
                _ReleaseDC(None, self.screen_dc)
                self.screen_dc = None
        finally:
            _UnregisterClassW(self.class_name, self.hinst)


class _Stop(Exception):
    pass


# ── Public API ───────────────────────────────────────────────────────────────

class Overlay:
    """Floating status pill. All methods are thread-safe, non-blocking and never raise.

    The window never takes focus and is click-through. Calls before ``start()``
    or after ``stop()`` are ignored (``set_position``/``set_theme`` are remembered).
    """

    def __init__(self, position: str = "bottom", theme: str = "dark") -> None:
        self._position = position if position in ("bottom", "top") else "bottom"
        self._theme = theme or "dark"
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._cmds: "queue.SimpleQueue[tuple[str, tuple]]" = queue.SimpleQueue()
        self._levels: collections.deque[float] = collections.deque(maxlen=256)
        self._event = None
        self._hwnd = None                   # for diagnostics / previews
        self.failed = False                 # True if the window could not be created

    # -- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        if not _WIN:
            return
        with self._lock:
            if self._running:
                return
            try:
                _ensure_process_dpi_awareness()
                self._event = _CreateEventW(None, False, False, None)
                if not self._event:
                    raise OSError(ctypes.get_last_error(), "CreateEventW failed")
                self._cmds = queue.SimpleQueue()
                self._levels.clear()
                self.failed = False
                self._running = True
                self._thread = threading.Thread(target=self._run, name="speakkkk-overlay", daemon=True)
                self._thread.start()
            except Exception:
                log.exception("overlay: start failed")
                self._running = False
                self.failed = True

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            thread, event = self._thread, self._event
            self._cmds.put(("stop", ()))
            try:
                _SetEvent(event)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
            if thread.is_alive():
                log.warning("overlay: UI thread did not exit in time")
                return                                  # leak the event rather than close it under the thread
        with self._lock:
            if self._event == event and not self._running:
                try:
                    _CloseHandle(event)
                except Exception:
                    pass
                self._event = None
            self._thread = None

    # -- commands --------------------------------------------------------------

    def _post(self, cmd: str, *args: Any) -> None:
        try:
            with self._lock:
                if not self._running:
                    return
                self._cmds.put((cmd, args))
                _SetEvent(self._event)
        except Exception:
            log.debug("overlay: post %s failed", cmd, exc_info=True)

    def show_recording(self, hotkey_hint: str = "") -> None:
        self._post("recording", str(hotkey_hint or ""))

    def set_level(self, level: float) -> None:
        # Hot path (~30×/s from the audio thread): a bare deque append, no lock, no wakeup.
        if self._running:
            self._levels.append(level)

    def show_transcribing(self) -> None:
        self._post("transcribing")

    def show_done(self, text: str) -> None:
        self._post("done", str(text or ""))

    def show_error(self, message: str) -> None:
        self._post("error", str(message or ""))

    def show_message(self, message: str) -> None:
        self._post("message", str(message or ""))

    def hide(self) -> None:
        self._post("hide")

    def set_position(self, position: str) -> None:
        if position in ("bottom", "top"):
            self._position = position
            self._post("position")

    def set_theme(self, theme: str) -> None:
        self._theme = theme or "dark"
        self._post("theme")

    # -- UI thread -------------------------------------------------------------

    def _run(self) -> None:
        win = None
        hires = False
        try:
            try:
                if _SetThreadDpiAwarenessContext is not None:
                    _SetThreadDpiAwarenessContext(W.HANDLE(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2))
                win = _LayeredWindow()
                self._hwnd = win.hwnd
            except Exception:
                log.exception("overlay: could not create the overlay window")
                self.failed = True
                self._drain_until_stop()
                return

            st = {"mode": _theme.resolve_mode(self._theme), "scale": 1.0, "work": (0, 0, 1920, 1080),
                  "dirty": True, "settings": False}
            renderer = PillRenderer(st["mode"], 1.0)
            anim = OverlayAnimator(renderer, _reduced_motion())

            def on_settings(msg: int) -> None:
                st["settings"] = True

            win.on_settings_change = on_settings
            handles = (W.HANDLE * 1)(self._event)
            last_frame = 0.0
            frame_dt = 1.0 / FPS
            render_errors = 0

            def ensure_renderer(scale: float) -> None:
                nonlocal renderer
                mode = _theme.resolve_mode(self._theme)
                if mode != renderer.mode or abs(scale - renderer.scale) > 1e-3:
                    renderer = PillRenderer(mode, scale)
                    anim.set_renderer(renderer)
                    st["dirty"] = True

            def anchor() -> None:
                work, dpi = _monitor_at_cursor()
                st["work"] = work
                anim.reduced = _reduced_motion()
                ensure_renderer(dpi / 96.0)

            while True:
                now = time.perf_counter()
                # 1) commands
                while True:
                    try:
                        cmd, args = self._cmds.get_nowait()
                    except queue.Empty:
                        break
                    if cmd == "stop":
                        raise _Stop
                    now = time.perf_counter()
                    if cmd in ("recording", "transcribing", "done", "error", "message") and anim.is_hidden(now):
                        anchor()
                    if cmd == "recording":
                        self._levels.clear()
                        anim.show_recording(now, *args)
                    elif cmd == "transcribing":
                        anim.show_transcribing(now)
                    elif cmd == "done":
                        anim.show_done(now, *args)
                    elif cmd == "error":
                        anim.show_error(now, *args)
                    elif cmd == "message":
                        anim.show_message(now, *args)
                    elif cmd == "hide":
                        anim.hide(now)
                    elif cmd == "theme":
                        ensure_renderer(renderer.scale)
                    elif cmd == "position":
                        st["dirty"] = True
                    st["dirty"] = True

                # 2) window messages
                win.pump()
                if st["settings"]:
                    st["settings"] = False
                    ensure_renderer(renderer.scale)
                    if not anim.is_hidden(now):
                        work, _ = _monitor_at_cursor()
                        st["work"] = work
                        st["dirty"] = True

                # 3) animate + present
                now = time.perf_counter()
                timeout = INFINITE
                if anim.is_hidden(now) and not anim.layers:
                    win.hide()
                    if hires and _timeEndPeriod:
                        _timeEndPeriod(1)
                        hires = False
                else:
                    levels = []
                    try:
                        while True:
                            levels.append(float(self._levels.popleft()))
                    except IndexError:
                        pass
                    except (TypeError, ValueError):
                        levels = [0.0]
                    anim.feed_levels(levels)
                    moving = anim.tick(now)
                    if anim.is_hidden(now):
                        win.hide()
                        if hires and _timeEndPeriod:
                            _timeEndPeriod(1)
                            hires = False
                    elif moving or st["dirty"]:
                        if not hires and _timeBeginPeriod:
                            _timeBeginPeriod(1)
                            hires = True
                        try:
                            w, op, off, ops = anim.scene(now)
                            frame = renderer.render(w, ops, op)
                            s = renderer.scale
                            l, t, r_, b = st["work"]
                            wi = renderer._wi(w)
                            x = int(round((l + r_) / 2.0 - renderer.mx - wi / 2.0))
                            if self._position == "top":
                                pill_top = t + EDGE_MARGIN * s - off
                            else:
                                pill_top = b - EDGE_MARGIN * s - renderer.h + off
                            win.present(frame, x, int(round(pill_top - renderer.mt)))
                            st["dirty"] = False
                            render_errors = 0
                        except Exception:
                            render_errors += 1
                            if render_errors <= 3:
                                log.exception("overlay: frame failed")
                            if render_errors > 30:
                                anim.hide(now)
                        last_frame = now
                        if moving:
                            timeout = max(0, int((last_frame + frame_dt - time.perf_counter()) * 1000))
                    if not moving and anim.hide_at is not None:
                        timeout = max(0, int((anim.hide_at - time.perf_counter()) * 1000) + 1)
                    if moving and timeout == INFINITE:
                        timeout = 0
                _MsgWaitForMultipleObjectsEx(1, handles, timeout, QS_ALLINPUT, MWMO_INPUTAVAILABLE)
        except _Stop:
            pass
        except Exception:
            log.exception("overlay: UI thread crashed")
            self.failed = True
        finally:
            if hires and _timeEndPeriod:
                _timeEndPeriod(1)
            if win is not None:
                try:
                    win.hide()
                    win.destroy()
                except Exception:
                    log.debug("overlay: destroy failed", exc_info=True)
            self._hwnd = None

    def _drain_until_stop(self) -> None:
        while True:
            try:
                cmd, _ = self._cmds.get(timeout=0.5)
            except queue.Empty:
                if not self._running:
                    return
                continue
            if cmd == "stop":
                return
