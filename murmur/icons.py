"""Tray icon images — a crisp, minimal microphone glyph per app state.

Rendered at 4x supersample and LANCZOS-downscaled (Pillow resamples RGBA in
premultiplied space, so edges stay clean).

States
------
idle          neutral glyph on transparent (white-ish on a dark taskbar)
recording     recording-color disc with the mic knocked out
transcribing  accent disc with the mic knocked out
loading       muted, outlined (hollow) mic — "not ready yet"
error         neutral glyph with a danger badge (with a transparent gap ring)

``theme`` is ``"dark" | "light" | "system"``; for ``"system"`` the *taskbar*
mode (``SystemUsesLightTheme``) is used, since that is what the icon sits on.
"""

from __future__ import annotations

import functools
from typing import Literal

from PIL import Image, ImageChops, ImageDraw

from . import theme as _theme

State = Literal["idle", "recording", "transcribing", "loading", "error"]
STATES: tuple[str, ...] = ("idle", "recording", "transcribing", "loading", "error")
SIZES: tuple[int, ...] = (16, 20, 24, 32, 48, 64)

_SS = 4          # supersample factor
_UNIT = 64.0     # glyph geometry is authored on a 64-unit grid


def tray_icon(state: State, theme: str = "dark", size: int = 64) -> Image.Image:
    """RGBA ``size``x``size`` tray image for ``state``. Unknown states render as idle."""
    if state not in STATES:
        state = "idle"
    theme = (theme or "dark").lower()
    if theme == "system":
        mode = "light" if _theme.system_uses_light_theme() else "dark"
    else:
        mode = _theme.resolve_mode(theme)
    size = max(8, min(int(size), 256))
    return _render(state, mode, size).copy()


def icon_sizes(state: State, theme: str = "dark") -> dict[int, Image.Image]:
    """All common tray sizes (16/20/24/32/48/64) for building a multi-size .ico."""
    return {s: tray_icon(state, theme, s) for s in SIZES}


# ── Rendering ────────────────────────────────────────────────────────────────

def _mask(px: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    m = Image.new("L", (px, px), 0)
    return m, ImageDraw.Draw(m)


def _mic_mask(px: int, *, scale: float = 1.0, hollow: bool = False, stroke: float = 5.0) -> Image.Image:
    """Microphone glyph coverage mask (``px`` square), centered, scaled by ``scale``."""
    m, d = _mask(px)
    k = px / _UNIT * scale
    ox = oy = px * (1 - scale) / 2

    def P(x: float, y: float) -> tuple[float, float]:
        return (ox + x * k, oy + y * k)

    sw = stroke * k
    # Capsule: x 23..41, y 6..36 (radius 9)
    cap = [P(23, 6), P(41, 36)]
    if hollow:
        d.rounded_rectangle([*cap[0], *cap[1]], radius=9 * k, outline=255, width=max(1, round(sw)))
    else:
        d.rounded_rectangle([*cap[0], *cap[1]], radius=9 * k, fill=255)
    # Stand: lower half of a circle centered (32, 27) r=16 (stroke centered on the radius)
    r = 16
    box = [*P(32 - r - stroke / 2, 27 - r - stroke / 2), *P(32 + r + stroke / 2, 27 + r + stroke / 2)]
    d.arc(box, start=0, end=180, fill=255, width=max(1, round(sw)))
    # Round caps for the arc ends
    for x in (32 - r, 32 + r):
        cx, cy = P(x, 27)
        d.ellipse([cx - sw / 2, cy - sw / 2, cx + sw / 2, cy + sw / 2], fill=255)
    # Stem with round end
    sx, sy0 = P(32, 27 + r)
    _, sy1 = P(32, 57)
    d.rectangle([sx - sw / 2, sy0, sx + sw / 2, sy1], fill=255)
    d.ellipse([sx - sw / 2, sy1 - sw / 2, sx + sw / 2, sy1 + sw / 2], fill=255)
    return m


def _solid(px: int, rgba: tuple[int, int, int, int], mask: Image.Image) -> Image.Image:
    img = Image.new("RGBA", (px, px), rgba[:3] + (0,))
    alpha = mask if rgba[3] == 255 else mask.point(lambda v: v * rgba[3] // 255)
    img.putalpha(alpha)
    return img


@functools.lru_cache(maxsize=128)
def _render(state: str, mode: str, size: int) -> Image.Image:
    pal = _theme.LIGHT if mode == "light" else _theme.DARK
    px = size * _SS
    # Small sizes get a slightly heavier stroke so the 1px features survive.
    stroke = 5.0 if size >= 32 else 5.6 if size >= 20 else 6.2
    neutral = (255, 255, 255, 255) if mode == "dark" else pal["text"]

    if state in ("recording", "transcribing"):
        color = pal["recording"] if state == "recording" else pal["accent"]
        disc, d = _mask(px)
        inset = px * 0.5 / _UNIT
        d.ellipse([inset, inset, px - inset, px - inset], fill=255)
        glyph = _mic_mask(px, scale=0.64, stroke=stroke * 1.1)
        alpha = ImageChops.subtract(disc, glyph)             # knock the mic out of the disc
        out = _solid(px, color, alpha)
    elif state == "loading":
        out = _solid(px, pal["text_muted"], _mic_mask(px, hollow=True, stroke=stroke))
    elif state == "error":
        glyph = _mic_mask(px, stroke=stroke)
        badge, bd = _mask(px)
        gap, gd = _mask(px)
        cx, cy, r, g = 51 * px / _UNIT, 51 * px / _UNIT, 10.5 * px / _UNIT, 4.5 * px / _UNIT
        bd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        gd.ellipse([cx - r - g, cy - r - g, cx + r + g, cy + r + g], fill=255)
        glyph = ImageChops.subtract(glyph, gap)
        out = _solid(px, neutral, glyph)
        out.alpha_composite(_solid(px, pal["danger"], badge))
    else:  # idle
        out = _solid(px, neutral, _mic_mask(px, stroke=stroke))

    return out.resize((size, size), Image.LANCZOS)


# ── App icon (desktop shortcut / taskbar) ────────────────────────────────────

APP_ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


@functools.lru_cache(maxsize=16)
def _app_icon(size: int) -> Image.Image:
    """Rounded dark tile (Windows 11 proportions) with the accent mic glyph."""
    px = size * _SS
    # Tile: subtle vertical gradient from raised surface to bg, hairline edge.
    top, bottom = (0x22, 0x25, 0x2B), (0x0E, 0x0F, 0x12)
    grad = Image.new("RGBA", (1, px))
    for y in range(px):
        t = y / max(1, px - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)) + (255,))
    grad = grad.resize((px, px))
    inset = round(px * 0.04)
    radius = round(px * 0.225)
    tile_mask, d = _mask(px)
    d.rounded_rectangle([inset, inset, px - 1 - inset, px - 1 - inset], radius=radius, fill=255)
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    img.paste(grad, (0, 0), tile_mask)
    edge, e = _mask(px)
    e.rounded_rectangle([inset, inset, px - 1 - inset, px - 1 - inset], radius=radius,
                        outline=255, width=max(1, round(px * 0.012)))
    img.alpha_composite(_solid(px, (255, 255, 255, 34), edge))
    # Glyph: accent mic, slightly heavier stroke at small sizes so it survives 16 px.
    stroke = 6.5 if size <= 24 else 5.5
    img.alpha_composite(_solid(px, (0x8A, 0xB4, 0xF8, 255), _mic_mask(px, scale=0.62, stroke=stroke)))
    return img.resize((size, size), Image.LANCZOS)


def app_icon(size: int = 256) -> Image.Image:
    return _app_icon(int(size)).copy()


def save_app_ico(path) -> None:
    """Write a multi-resolution .ico (16 → 256 px) for shortcuts and windows."""
    images = [app_icon(s) for s in APP_ICON_SIZES]
    images[-1].save(path, format="ICO", sizes=[(s, s) for s in APP_ICON_SIZES], append_images=images[:-1])
