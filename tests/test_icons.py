import numpy as np
import pytest
from PIL import Image

from speakkkk import icons, theme
from speakkkk.icons import STATES, tray_icon


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("mode", ["dark", "light", "system"])
def test_every_state_and_theme(state, mode):
    img = tray_icon(state, mode)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGBA"
    assert img.size == (64, 64)
    alpha = img.getchannel("A")
    lo, hi = alpha.getextrema()
    assert hi == 255, "glyph should have fully opaque pixels"
    assert lo == 0, "icon should have a transparent background somewhere"


@pytest.mark.parametrize("size", [16, 20, 24, 32, 48, 64])
def test_sizes(size):
    for state in STATES:
        assert tray_icon(state, "dark", size).size == (size, size)


def test_icon_sizes_helper():
    sizes = icons.icon_sizes("idle", "dark")
    assert set(sizes) == set(icons.SIZES)


def test_states_are_distinct():
    data = {s: tray_icon(s, "dark").tobytes() for s in STATES}
    assert len(set(data.values())) == len(STATES)


def test_colors_follow_theme():
    rec = tray_icon("recording", "dark").convert("RGBA")
    # Center-left of the disc (outside the knocked-out glyph) carries the recording color.
    px = rec.getpixel((10, 32))
    assert px[3] == 255
    assert px[:3] == theme.DARK["recording"][:3]
    rec_light = tray_icon("recording", "light").getpixel((10, 32))
    assert rec_light[:3] == theme.LIGHT["recording"][:3]


def test_idle_glyph_contrast_per_theme():
    def mean_rgb(img):
        a = np.asarray(img)
        return a[a[..., 3] > 200][:, :3].mean()

    assert mean_rgb(tray_icon("idle", "dark")) > 200      # light glyph for dark taskbars
    assert mean_rgb(tray_icon("idle", "light")) < 60      # dark glyph for light taskbars


def test_recording_glyph_is_knocked_out():
    img = tray_icon("recording", "dark")
    assert img.getpixel((32, 22))[3] < 40                 # capsule center is transparent


def test_error_has_danger_badge():
    img = tray_icon("error", "dark")
    r, g, b, a = img.getpixel((51, 51))
    assert a == 255 and (r, g, b) == theme.DARK["danger"][:3]


def test_returns_copies_and_unknown_state_falls_back():
    a = tray_icon("idle")
    a.putpixel((0, 0), (1, 2, 3, 255))
    assert tray_icon("idle").getpixel((0, 0)) != (1, 2, 3, 255)
    assert tray_icon("bogus").tobytes() == tray_icon("idle").tobytes()  # type: ignore[arg-type]


def test_theme_tokens_and_resolve(monkeypatch):
    for pal in (theme.DARK, theme.LIGHT):
        assert set(theme.TOKENS) <= set(pal)
        assert all(len(v) == 4 for v in pal.values())
    assert theme.DARK["border"] == (255, 255, 255, 20)
    assert theme.parse_color("#8AB4F8") == (0x8A, 0xB4, 0xF8, 255)
    assert theme.to_hex((0x8A, 0xB4, 0xF8, 255)) == "#8AB4F8"
    assert theme.resolve("dark")["mode"] == "dark"
    assert theme.resolve("light")["surface"] == (255, 255, 255, 255)
    monkeypatch.setattr(theme, "apps_use_light_theme", lambda: True)
    assert theme.resolve("system")["mode"] == "light"
    monkeypatch.setattr(theme, "apps_use_light_theme", lambda: False)
    assert theme.resolve("system")["mode"] == "dark"
    assert theme.resolve("nonsense")["mode"] == "dark"


def test_easing_and_fonts():
    e = theme.ease_out
    assert e(0) == 0 and e(1) == 1
    vals = [e(i / 20) for i in range(21)]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
    assert e(0.5) > 0.8                                   # strong ease-out
    font = theme.load_font(13, 400)
    assert font.getlength("Hello") > 10
