import ctypes
import struct
import sys
import time

import pytest

from speakkkk import injector as inj
from speakkkk.injector import (
    INPUT, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, VK_RETURN, VK_SHIFT, VK_TAB,
    InjectionError, TextInjector, batch_events, text_to_events, utf16_units,
)

win_only = pytest.mark.skipif(sys.platform != "win32", reason="Win32 clipboard/SendInput")
IS_64 = ctypes.sizeof(ctypes.c_void_p) == 8


# ── pure parts ───────────────────────────────────────────────────────────────

def test_struct_sizes_match_win32_abi():
    if IS_64:
        assert ctypes.sizeof(INPUT) == 40
        assert ctypes.sizeof(KEYBDINPUT) == 24
        assert ctypes.sizeof(inj.MOUSEINPUT) == 32
        assert INPUT.u.offset == 8  # union aligned to 8 after the DWORD type
    else:
        assert ctypes.sizeof(INPUT) == 28
        assert ctypes.sizeof(KEYBDINPUT) == 16
    assert ctypes.sizeof(inj.HARDWAREINPUT) == 8
    assert ctypes.sizeof(inj.ULONG_PTR) == ctypes.sizeof(ctypes.c_void_p)
    assert ctypes.sizeof(inj.HGLOBAL) == ctypes.sizeof(ctypes.c_void_p)


@win_only
def test_handle_returning_functions_are_pointer_sized():
    # The classic x64 bug: default restype c_int truncates handles.
    for fn in (inj.GetClipboardData, inj.SetClipboardData, inj.GlobalAlloc, inj.GlobalLock,
               inj.GlobalFree, inj.GetForegroundWindow, inj.CreateWindowExW, inj.OpenProcess):
        assert fn.restype in (ctypes.c_void_p,), fn.__name__
    assert inj.GlobalSize.restype is ctypes.c_size_t
    assert inj.SendInput.argtypes[1] is inj.LPINPUT


def test_utf16_units_bmp_and_surrogates():
    assert utf16_units("a") == [0x61]
    assert utf16_units("é") == [0xE9]
    assert utf16_units("😀") == [0xD83D, 0xDE00]
    assert utf16_units("𝄞") == [0xD834, 0xDD1E]


def _describe(ev):
    k = ev.ki
    assert ev.type == inj.INPUT_KEYBOARD
    assert k.dwExtraInfo == inj.INJECTED_MARKER
    up = bool(k.dwFlags & KEYEVENTF_KEYUP)
    if k.dwFlags & KEYEVENTF_UNICODE:
        assert k.wVk == 0
        return ("u", k.wScan, up)
    return ("vk", k.wVk, up)


def flat(groups):
    return [_describe(e) for g in groups for e in g]


def test_text_to_events_plain():
    groups = text_to_events("hi")
    assert len(groups) == 2
    assert flat(groups) == [("u", 0x68, False), ("u", 0x68, True), ("u", 0x69, False), ("u", 0x69, True)]


def test_text_to_events_surrogate_pair_is_one_group():
    groups = text_to_events("a😀")
    assert len(groups) == 2
    assert flat([groups[1]]) == [
        ("u", 0xD83D, False), ("u", 0xD83D, True),
        ("u", 0xDE00, False), ("u", 0xDE00, True),
    ]


def test_text_to_events_newlines_and_tabs():
    groups = text_to_events("a\nb\r\nc\rd\te")
    assert flat(groups) == [
        ("u", ord("a"), False), ("u", ord("a"), True),
        ("vk", VK_SHIFT, False), ("vk", VK_RETURN, False), ("vk", VK_RETURN, True), ("vk", VK_SHIFT, True),   # Shift+Enter
        ("u", ord("b"), False), ("u", ord("b"), True),
        ("vk", VK_SHIFT, False), ("vk", VK_RETURN, False), ("vk", VK_RETURN, True), ("vk", VK_SHIFT, True),   # \r\n -> one
        ("u", ord("c"), False), ("u", ord("c"), True),
        ("vk", VK_SHIFT, False), ("vk", VK_RETURN, False), ("vk", VK_RETURN, True), ("vk", VK_SHIFT, True),   # lone \r
        ("u", ord("d"), False), ("u", ord("d"), True),
        ("vk", VK_TAB, False), ("vk", VK_TAB, True),
        ("u", ord("e"), False), ("u", ord("e"), True),
    ]


def test_batch_events_never_splits_groups():
    text = "ab😀" * 30 + "\n" + "x" * 50
    groups = text_to_events(text)
    batches = batch_events(groups, max_events=10)
    assert all(len(b) <= 10 for b in batches)
    assert [_describe(e) for b in batches for e in b] == flat(groups)
    # every batch starts at a group boundary: never on a low surrogate or a key-up
    for b in batches:
        kind, code, up = _describe(b[0])
        assert not up
        assert not (kind == "u" and 0xDC00 <= code <= 0xDFFF)


def test_batch_events_oversized_group_kept_whole():
    groups = text_to_events("😀")
    assert batch_events(groups, max_events=1) == [groups[0]]
    assert batch_events([], max_events=8) == []


def test_empty_text_is_noop():
    TextInjector().inject("")  # must not touch anything, on any OS


def test_attributes_are_mutable():
    t = TextInjector(method="type", restore_clipboard=False)
    assert (t.method, t.restore_clipboard) == ("type", False)
    t.method, t.restore_clipboard = "paste", True
    assert (t.method, t.restore_clipboard) == ("paste", True)


# ── clipboard integration (real clipboard, no keystrokes) ─────────────────────

def _read_text():
    data = inj.snapshot_clipboard().get(inj.CF_UNICODETEXT)
    if data is None:
        return None
    return data.decode("utf-16-le", "ignore").split("\0", 1)[0]


def _put(formats):
    with inj._Clipboard():
        inj.EmptyClipboard()
        for fmt, data in formats:
            assert inj._put_hglobal(fmt, data)


def _text_bytes(s):
    return (s + "\0").encode("utf-16-le")


@pytest.fixture
def real_clipboard():
    """Save and restore the developer's clipboard around clipboard tests."""
    saved = inj.snapshot_clipboard()
    try:
        yield
    finally:
        try:
            inj.restore_clipboard(saved)
        except Exception:
            pass


@pytest.fixture
def no_keys(monkeypatch):
    """Capture keystrokes instead of sending them."""
    sent = []
    monkeypatch.setattr(inj, "_send", lambda events: sent.append([_describe(e) for e in events]))
    monkeypatch.setattr(inj, "release_modifiers", lambda wait=0.4: None)
    monkeypatch.setattr(inj, "foreground_blocked", lambda hwnd=None: False)
    monkeypatch.setattr(inj, "_response_time", lambda hwnd, timeout_ms=500: 0.0)
    return sent


@win_only
def test_clipboard_roundtrip_preserves_custom_and_image_formats(real_clipboard):
    custom = inj.register_format("speakkkk.test.custom")
    payload = bytes(range(256)) * 3
    # A minimal 2x1 24-bit BITMAPINFOHEADER DIB.
    dib = struct.pack("<IiiHHIIiiII", 40, 2, 1, 1, 24, 0, 8, 0, 0, 0, 0) + b"\x00\x00\xff\xff\x00\x00\x00\x00"
    _put([(inj.CF_UNICODETEXT, _text_bytes("original ü 😀")), (custom, payload), (8, dib)])  # 8 = CF_DIB

    snap = inj.snapshot_clipboard()
    assert snap.get(custom)[: len(payload)] == payload
    assert snap.get(8)[: len(dib)] == dib
    assert inj.CF_BITMAP in snap.skipped or inj.CF_BITMAP not in [f for f, _ in snap.formats]

    seq = inj.set_clipboard_text("transcript")
    assert seq == inj.GetClipboardSequenceNumber()
    assert _read_text() == "transcript"
    over = inj.snapshot_clipboard()
    assert over.get(custom) is None
    assert over.get(inj.register_format(inj.FMT_CAN_INCLUDE_HISTORY)) == b"\0\0\0\0"
    assert over.get(inj.register_format(inj.FMT_CAN_UPLOAD_CLOUD)) == b"\0\0\0\0"
    assert over.get(inj.register_format(inj.FMT_EXCLUDE_MONITOR)) is not None

    inj.restore_clipboard(snap)
    assert _read_text() == "original ü 😀"
    after = inj.snapshot_clipboard()
    assert after.get(custom)[: len(payload)] == payload
    assert after.get(8)[: len(dib)] == dib


@win_only
def test_restore_empty_snapshot_empties_clipboard(real_clipboard):
    inj.set_clipboard_text("x")
    inj.restore_clipboard(inj.ClipboardSnapshot())
    assert _read_text() is None


@win_only
def test_paste_sends_ctrl_v_and_restores(real_clipboard, no_keys):
    custom = inj.register_format("speakkkk.test.custom")
    _put([(inj.CF_UNICODETEXT, _text_bytes("user text")), (custom, b"keep me")])
    t = TextInjector()
    t0 = time.perf_counter()
    t.inject("dictated words")
    assert time.perf_counter() - t0 < 0.3  # the restore doesn't block
    assert no_keys == [[("vk", inj.VK_CONTROL, False), ("vk", inj.VK_V, False),
                        ("vk", inj.VK_V, True), ("vk", inj.VK_CONTROL, True)]]
    assert _read_text() == "dictated words"
    t.flush()
    assert _read_text() == "user text"
    assert inj.snapshot_clipboard().get(custom)[:7] == b"keep me"


@win_only
def test_paste_does_not_clobber_new_copy(real_clipboard, no_keys):
    inj.set_clipboard_text("before")
    t = TextInjector()
    t.restore_delay_min = 0.3
    t.inject("dictated")
    inj.set_clipboard_text("user copied this meanwhile")
    t.flush()
    assert _read_text() == "user copied this meanwhile"


@win_only
def test_back_to_back_injections_restore_original(real_clipboard, no_keys):
    inj.set_clipboard_text("the original")
    t = TextInjector()
    t.inject("first")
    t.inject("second")
    assert _read_text() == "second"
    assert len(no_keys) == 2
    t.flush()
    assert _read_text() == "the original"


@win_only
def test_paste_without_restore_leaves_transcript(real_clipboard, no_keys):
    inj.set_clipboard_text("old")
    t = TextInjector(restore_clipboard=False)
    t.inject("kept")
    t.flush()
    assert _read_text() == "kept"


@win_only
def test_type_mode_does_not_touch_clipboard(real_clipboard, no_keys):
    inj.set_clipboard_text("untouched")
    seq = inj.GetClipboardSequenceNumber()
    t = TextInjector(method="type")
    t.type_batch = 6
    t.inject("ab😀\n")
    assert inj.GetClipboardSequenceNumber() == seq
    events = [e for batch in no_keys for e in batch]
    assert events == flat(text_to_events("ab😀\n"))
    assert all(len(b) <= 6 for b in no_keys)


@win_only
def test_sendinput_failure_raises(monkeypatch):
    monkeypatch.setattr(inj, "SendInput", lambda n, arr, size: 0)
    with pytest.raises(InjectionError):
        inj._send(inj._ctrl_v_events())


@win_only
def test_sendinput_receives_correct_cbsize(monkeypatch):
    seen = {}

    def fake(n, arr, size):
        seen.update(n=n, size=size, first=arr[0].ki.wVk)
        return n
    monkeypatch.setattr(inj, "SendInput", fake)
    inj._send(inj._ctrl_v_events())
    assert seen == {"n": 4, "size": ctypes.sizeof(INPUT), "first": inj.VK_CONTROL}


@win_only
def test_elevated_target_raises_and_leaves_text(real_clipboard, no_keys, monkeypatch):
    monkeypatch.setattr(inj, "foreground_blocked", lambda hwnd=None: True)
    inj.set_clipboard_text("old")
    with pytest.raises(InjectionError, match="administrator"):
        TextInjector().inject("for admin app")
    assert no_keys == []
    assert _read_text() == "for admin app"
    with pytest.raises(InjectionError, match="administrator"):
        TextInjector(method="type").inject("x")


@win_only
def test_foreground_blocked_is_safe():
    assert inj.foreground_blocked() in (True, False)
    assert inj.foreground_blocked(hwnd=None) in (True, False)
