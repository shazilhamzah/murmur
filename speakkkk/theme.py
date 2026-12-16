"""Design tokens for speakkkk's native (PIL-rendered) UI.

Mirrors the "Design language" table in ``docs/ARCHITECTURE.md`` so the overlay
and tray icons share one source of truth with the web UI.

Colors are exposed two ways:

* ``DARK`` / ``LIGHT``: ``{token: (r, g, b, a)}`` with 0-255 channels.
* ``DARK_HEX`` / ``LIGHT_HEX``: ``{token: "#rrggbb" | "rgba(r,g,b,a)"}`` (CSS strings).

``resolve(theme)`` turns a config value (``"dark" | "light" | "system"``) into a
palette dict (RGBA tuples) plus ``"mode"`` (``"dark"``/``"light"``) and ``"hex"``.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

RGBA = tuple[int, int, int, int]

# ── Colors ───────────────────────────────────────────────────────────────────

TOKENS = (
    "bg", "surface", "surface_2", "border", "text", "text_muted",
    "accent", "recording", "processing", "success", "danger",
)

DARK_HEX: dict[str, str] = {
    "bg": "#0B0C0E",
    "surface": "#131418",
    "surface_2": "#1B1D22",
    "border": "rgba(255,255,255,0.08)",
    "text": "#E8EAED",
    "text_muted": "#9AA0A6",
    "accent": "#8AB4F8",
    "recording": "#F28B82",
    "processing": "#FDD663",
    "success": "#81C995",
    "danger": "#F28B82",
}

LIGHT_HEX: dict[str, str] = {
    "bg": "#F8F9FA",
    "surface": "#FFFFFF",
    "surface_2": "#F1F3F4",
    "border": "rgba(0,0,0,0.08)",
    "text": "#1F1F1F",
    "text_muted": "#5F6368",
    "accent": "#1A73E8",
    "recording": "#D93025",
    "processing": "#F9AB00",
    "success": "#1E8E3E",
    "danger": "#D93025",
}

_RGBA_RE = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*([\d.]+)\s*)?\)")


def parse_color(value: str) -> RGBA:
    """``"#rgb" | "#rrggbb" | "#rrggbbaa" | "rgba(r,g,b,a)"`` → ``(r, g, b, a)`` (0-255)."""
    value = value.strip()
    if value.startswith("#"):
        h = value[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) == 6:
            h += "ff"
        if len(h) != 8:
            raise ValueError(f"bad hex color: {value!r}")
        return tuple(int(h[i:i + 2], 16) for i in range(0, 8, 2))  # type: ignore[return-value]
    m = _RGBA_RE.fullmatch(value)
    if not m:
        raise ValueError(f"bad color: {value!r}")
    r, g, b = (int(m.group(i)) for i in (1, 2, 3))
    a = float(m.group(4)) if m.group(4) is not None else 1.0
    return (r, g, b, int(round(max(0.0, min(1.0, a)) * 255)))


def to_hex(rgba: RGBA) -> str:
    r, g, b, a = rgba
    return f"#{r:02X}{g:02X}{b:02X}" if a == 255 else f"#{r:02X}{g:02X}{b:02X}{a:02X}"


def with_alpha(rgba: RGBA, alpha: float) -> RGBA:
    """Replace the alpha channel (``alpha`` in 0..1)."""
    return (rgba[0], rgba[1], rgba[2], int(round(max(0.0, min(1.0, alpha)) * 255)))


def mix(a: RGBA, b: RGBA, t: float) -> RGBA:
    """Linear interpolation between two RGBA colors (``t`` in 0..1)."""
    t = max(0.0, min(1.0, t))
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))  # type: ignore[return-value]


DARK: dict[str, RGBA] = {k: parse_color(v) for k, v in DARK_HEX.items()}
LIGHT: dict[str, RGBA] = {k: parse_color(v) for k, v in LIGHT_HEX.items()}

# Overlay ("pill") material per mode.  Shadows are (dy, blur_sigma, alpha) at 100 % DPI.
PILL: dict[str, dict] = {
    "dark": {
        "surface_alpha": 0.94,
        "shadows": ((1.0, 1.5, 0.30), (6.0, 9.0, 0.42)),
        "text_gamma": 0.82,     # <1 thickens light-on-dark text a touch (sRGB blending thins it)
    },
    "light": {
        "surface_alpha": 0.96,
        "shadows": ((1.0, 1.5, 0.10), (6.0, 9.0, 0.16)),
        "text_gamma": 1.0,
    },
}

# ── Type ─────────────────────────────────────────────────────────────────────

FONT_UI = ("Segoe UI Variable Display", "Segoe UI Variable Text", "Segoe UI", "Inter", "system-ui")
FONT_MONO = ("Cascadia Code", "Consolas", "monospace")

# CSS stacks (for the web UI, if it wants to import them)
FONT_UI_CSS = '"Segoe UI Variable Display", "Segoe UI Variable Text", "Segoe UI", Inter, system-ui, sans-serif'
FONT_MONO_CSS = '"Cascadia Code", Consolas, ui-monospace, monospace'

# ── Shape, space, motion ─────────────────────────────────────────────────────

RADIUS_CONTROL = 8
RADIUS_CARD = 12
RADIUS_PILL = 999
GRID = 4                       # spacing unit (px @ 100 %)

DURATION_FAST_MS = 120
DURATION_ENTER_MS = 180
DURATION_EXIT_MS = 140
DURATION_SLOW_MS = 220

EASE_OUT = (0.2, 0.8, 0.2, 1.0)          # cubic-bezier(.2,.8,.2,1)
EASE_OUT_CSS = "cubic-bezier(.2,.8,.2,1)"


def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> Callable[[float], float]:
    """Return an easing function ``f(t) -> progress`` for a CSS cubic-bezier."""

    def sample(a1: float, a2: float, t: float) -> float:
        return ((1 - 3 * a2 + 3 * a1) * t + (3 * a2 - 6 * a1)) * t * t + 3 * a1 * t

    def slope(a1: float, a2: float, t: float) -> float:
        return 3 * (1 - 3 * a2 + 3 * a1) * t * t + 2 * (3 * a2 - 6 * a1) * t + 3 * a1

    def ease(x: float) -> float:
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        t = x
        for _ in range(8):                      # Newton-Raphson
            err = sample(x1, x2, t) - x
            d = slope(x1, x2, t)
            if abs(err) < 1e-5:
                break
            if abs(d) < 1e-6:
                break
            t -= err / d
        if not 0.0 <= t <= 1.0 or abs(sample(x1, x2, t) - x) > 1e-3:   # bisection fallback
            lo, hi = 0.0, 1.0
            t = x
            for _ in range(30):
                v = sample(x1, x2, t)
                if abs(v - x) < 1e-6:
                    break
                lo, hi = (t, hi) if v < x else (lo, t)
                t = (lo + hi) / 2
        return sample(y1, y2, t)

    return ease


ease_out = cubic_bezier(*EASE_OUT)

# ── Theme resolution ─────────────────────────────────────────────────────────

_PERSONALIZE = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"


def _read_personalize(value: str) -> int | None:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PERSONALIZE) as key:
            data, _ = winreg.QueryValueEx(key, value)
            return int(data)
    except (OSError, ImportError, ValueError, TypeError):
        return None


def apps_use_light_theme() -> bool:
    """Windows "app mode" (HKCU ... Personalize\\AppsUseLightTheme). Defaults to dark."""
    return _read_personalize("AppsUseLightTheme") == 1


def system_uses_light_theme() -> bool:
    """Windows "system mode" (taskbar / tray). Defaults to dark."""
    return _read_personalize("SystemUsesLightTheme") == 1


def resolve_mode(theme: str | None) -> str:
    """``"dark" | "light" | "system"`` → ``"dark" | "light"``."""
    theme = (theme or "dark").lower()
    if theme == "system":
        return "light" if apps_use_light_theme() else "dark"
    return "light" if theme == "light" else "dark"


def resolve(theme: str | None = "dark") -> dict:
    """Palette for a config theme value.

    Returns ``{token: (r,g,b,a), ..., "mode": "dark"|"light", "hex": {token: str}}``.
    """
    mode = resolve_mode(theme)
    out: dict = dict(LIGHT if mode == "light" else DARK)
    out["mode"] = mode
    out["hex"] = dict(LIGHT_HEX if mode == "light" else DARK_HEX)
    return out


# ── Fonts ────────────────────────────────────────────────────────────────────

def font_dirs() -> list[Path]:
    dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    return dirs


# family -> list of (weight, filename); a single entry with weight None = variable font
_FONT_FILES: dict[str, list[tuple[int | None, str]]] = {
    "Segoe UI Variable": [(None, "SegUIVar.ttf")],
    "Segoe UI": [(300, "segoeuil.ttf"), (350, "segoeuisl.ttf"), (400, "segoeui.ttf"),
                 (600, "seguisb.ttf"), (700, "segoeuib.ttf")],
    "Inter": [(None, "InterVariable.ttf"), (None, "Inter-VariableFont_opsz,wght.ttf"),
              (400, "Inter-Regular.ttf"), (600, "Inter-SemiBold.ttf"), (700, "Inter-Bold.ttf")],
    "Cascadia Code": [(None, "CascadiaCode.ttf")],
    "Consolas": [(400, "consola.ttf"), (700, "consolab.ttf")],
    "Arial": [(400, "arial.ttf"), (700, "arialbd.ttf")],
}
_UI_ORDER = ("Segoe UI Variable", "Segoe UI", "Inter", "Arial")
_MONO_ORDER = ("Cascadia Code", "Consolas")


@functools.lru_cache(maxsize=64)
def find_font_file(weight: int = 400, mono: bool = False) -> tuple[str, bool] | None:
    """Best font file on disk for a weight → ``(path, is_variable)`` or ``None``."""
    for family in (_MONO_ORDER if mono else _UI_ORDER):
        candidates = []
        for w, name in _FONT_FILES[family]:
            for d in font_dirs():
                p = d / name
                if p.is_file():
                    candidates.append((w, str(p)))
                    break
        if not candidates:
            continue
        variable = [p for w, p in candidates if w is None]
        if variable:
            return variable[0], True
        w, p = min(candidates, key=lambda c: abs((c[0] or 400) - weight))
        return p, False
    return None


@functools.lru_cache(maxsize=128)
def load_font(size: float, weight: int = 400, mono: bool = False, optical: float | None = None):
    """Antialiased PIL font at ``size`` px.

    Prefers Segoe UI Variable (weight + optical-size axes), then Segoe UI static
    weights, Inter, Arial, and finally PIL's built-in font. Cached — don't mutate.
    """
    from PIL import ImageFont

    found = find_font_file(weight, mono)
    if found:
        path, variable = found
        try:
            font = ImageFont.truetype(path, size)
            if variable:
                try:
                    axes = font.get_variation_axes()
                    values = []
                    for axis in axes:
                        name = axis.get("name", b"")
                        name = name.decode() if isinstance(name, bytes) else str(name)
                        lo, hi = axis["minimum"], axis["maximum"]
                        if name.lower().startswith("weight"):
                            v = weight
                        elif name.lower().startswith("optical"):
                            v = optical if optical is not None else size * 0.75   # px → pt
                        else:
                            v = axis.get("default", lo)
                        values.append(max(lo, min(hi, v)))
                    font.set_variation_by_axes(values)
                except (OSError, AttributeError, KeyError):
                    pass
            return font
        except OSError:
            log.debug("theme: could not load font %s", path)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()
