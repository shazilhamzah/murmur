"""Put text into whatever window has keyboard focus, with plain Win32 calls.

Two methods:

``paste`` (default)
    1. Open the clipboard (retrying if another app holds it) and save a
       snapshot of every format that is an HGLOBAL: text, HTML, RTF, DIB
       images, file lists and so on.
    2. Put the transcript on the clipboard as ``CF_UNICODETEXT``, along with
       the markers that keep it out of Win+V history, cloud clipboard and
       clipboard managers.
    3. Release any modifier keys still held from the hotkey, then send Ctrl+V
       with ``SendInput``.
    4. On a background thread, after a short delay that adapts to how quickly
       the target app responds, put the snapshot back, but only if the
       clipboard sequence number shows that nobody copied anything since.

``type``
    Send the text as ``KEYEVENTF_UNICODE`` keystrokes, in batches. Surrogate
    pairs (emoji) become two UTF-16 code units, ``\\n`` becomes Enter and
    ``\\t`` becomes Tab. The clipboard is never touched.

Injections are serialized: a second ``inject()`` waits until the first one
has finished, or takes over its pending restore if one is still waiting.

The module imports on any OS so the pure parts can be tested anywhere.
:class:`TextInjector` itself needs Windows.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Iterable

log = logging.getLogger(__name__)

__all__ = [
    "TextInjector",
    "InjectionError",
    "ClipboardSnapshot",
    "INPUT",
    "KEYBDINPUT",
    "INJECTED_MARKER",
    "utf16_units",
    "text_to_events",
    "batch_events",
]


class InjectionError(RuntimeError):
    """The text could not be delivered. ``str(exc)`` is a message a user can read."""


# ── Win32 types and constants ────────────────────────────────────────────────

ULONG_PTR = ctypes.c_size_t           # pointer-sized unsigned int (8 bytes on x64)
HANDLE = ctypes.c_void_p              # every handle is pointer-sized, never c_int
HGLOBAL = HANDLE
HWND = HANDLE
LPVOID = ctypes.c_void_p
SIZE_T = ctypes.c_size_t

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_V = 0x56
# An unassigned virtual key. Tapping it before releasing Alt or Win stops that
# release from opening the menu bar or the Start menu (the same trick AutoHotkey uses).
VK_MASK = 0xE8

# Keys whose release we might have to synthesize, with the extended-key flag
# each one needs.
_MODIFIERS: tuple[tuple[int, bool], ...] = (
    (VK_LSHIFT, False), (VK_RSHIFT, False),
    (VK_LCONTROL, False), (VK_RCONTROL, True),
    (VK_LMENU, False), (VK_RMENU, True),
    (VK_LWIN, True), (VK_RWIN, True),
)

# Tag on every event we send, in dwExtraInfo, so a keyboard hook can tell
# our keystrokes apart from the user's.
INJECTED_MARKER = 0x53504B4B  # "SPKK"

CF_TEXT = 1
CF_BITMAP = 2
CF_METAFILEPICT = 3
CF_OEMTEXT = 7
CF_PALETTE = 9
CF_UNICODETEXT = 13
CF_ENHMETAFILE = 14
CF_HDROP = 15
CF_LOCALE = 16
CF_DIBV5 = 17
CF_OWNERDISPLAY = 0x0080
CF_DSPTEXT = 0x0081
CF_DSPBITMAP = 0x0082
CF_DSPMETAFILEPICT = 0x0083
CF_DSPENHMETAFILE = 0x008E
CF_PRIVATEFIRST = 0x0200
CF_PRIVATELAST = 0x02FF
CF_GDIOBJFIRST = 0x0300
CF_GDIOBJLAST = 0x03FF

# These formats hold GDI handles (or something else that isn't an HGLOBAL),
# so their bytes can't be copied.
_NON_HGLOBAL_FORMATS = frozenset({
    CF_BITMAP, CF_METAFILEPICT, CF_PALETTE, CF_ENHMETAFILE, CF_OWNERDISPLAY,
    CF_DSPBITMAP, CF_DSPMETAFILEPICT, CF_DSPENHMETAFILE,
})
# These registered formats point at a live OLE data object owned by the app
# that copied. Restoring their bytes alone would leave a dangling reference.
_SKIP_FORMAT_NAMES = frozenset({"DataObject", "Ole Private Data", "OlePrivateData"})

FMT_EXCLUDE_MONITOR = "ExcludeClipboardContentFromMonitorProcessing"
FMT_CAN_INCLUDE_HISTORY = "CanIncludeInClipboardHistory"
FMT_CAN_UPLOAD_CLOUD = "CanUploadToCloudClipboard"

GMEM_MOVEABLE = 0x0002
HWND_MESSAGE = -3

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TokenIntegrityLevel = 25
ERROR_ACCESS_DENIED = 5

SMTO_ABORTIFHUNG = 0x0002
WM_NULL = 0x0000

# Snapshot limits. Some apps (Excel, for example) offer dozens of
# delayed-render formats, and asking for each one makes the app render it.
_SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024
_SNAPSHOT_TIME_BUDGET_S = 1.0


# ── SendInput structures (sizes must match the Win32 ABI exactly) ────────────

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


LPINPUT = ctypes.POINTER(INPUT)


class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
    # SID_AND_ATTRIBUTES { PSID Sid; DWORD Attributes; }
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


# ── DLL bindings ─────────────────────────────────────────────────────────────
# Private WinDLL instances, so the argtypes set here can't clash with other
# libraries (keyboard, pystray) that set their own on ctypes.windll.user32.

_user32 = _kernel32 = _advapi32 = None
MapVirtualKeyW = None  # bound below on Windows; _scan_code() falls back to 0 elsewhere


def _bind(dll, name: str, restype, *argtypes):
    fn = getattr(dll, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    OpenClipboard = _bind(_user32, "OpenClipboard", wintypes.BOOL, HWND)
    CloseClipboard = _bind(_user32, "CloseClipboard", wintypes.BOOL)
    EmptyClipboard = _bind(_user32, "EmptyClipboard", wintypes.BOOL)
    EnumClipboardFormats = _bind(_user32, "EnumClipboardFormats", wintypes.UINT, wintypes.UINT)
    GetClipboardData = _bind(_user32, "GetClipboardData", HANDLE, wintypes.UINT)
    SetClipboardData = _bind(_user32, "SetClipboardData", HANDLE, wintypes.UINT, HANDLE)
    RegisterClipboardFormatW = _bind(_user32, "RegisterClipboardFormatW", wintypes.UINT, wintypes.LPCWSTR)
    GetClipboardFormatNameW = _bind(_user32, "GetClipboardFormatNameW", ctypes.c_int,
                                    wintypes.UINT, wintypes.LPWSTR, ctypes.c_int)
    GetClipboardSequenceNumber = _bind(_user32, "GetClipboardSequenceNumber", wintypes.DWORD)
    GetOpenClipboardWindow = _bind(_user32, "GetOpenClipboardWindow", HWND)
    IsClipboardFormatAvailable = _bind(_user32, "IsClipboardFormatAvailable", wintypes.BOOL, wintypes.UINT)
    CreateWindowExW = _bind(_user32, "CreateWindowExW", HWND,
                            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            HWND, HANDLE, HANDLE, LPVOID)
    DestroyWindow = _bind(_user32, "DestroyWindow", wintypes.BOOL, HWND)
    SendInput = _bind(_user32, "SendInput", wintypes.UINT, wintypes.UINT, LPINPUT, ctypes.c_int)
    GetAsyncKeyState = _bind(_user32, "GetAsyncKeyState", wintypes.SHORT, ctypes.c_int)
    MapVirtualKeyW = _bind(_user32, "MapVirtualKeyW", wintypes.UINT, wintypes.UINT, wintypes.UINT)
    GetForegroundWindow = _bind(_user32, "GetForegroundWindow", HWND)
    GetWindowThreadProcessId = _bind(_user32, "GetWindowThreadProcessId", wintypes.DWORD,
                                     HWND, ctypes.POINTER(wintypes.DWORD))
    SendMessageTimeoutW = _bind(_user32, "SendMessageTimeoutW", ctypes.c_ssize_t,
                                HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t,
                                wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t))

    GlobalAlloc = _bind(_kernel32, "GlobalAlloc", HGLOBAL, wintypes.UINT, SIZE_T)
    GlobalLock = _bind(_kernel32, "GlobalLock", LPVOID, HGLOBAL)
    GlobalUnlock = _bind(_kernel32, "GlobalUnlock", wintypes.BOOL, HGLOBAL)
    GlobalSize = _bind(_kernel32, "GlobalSize", SIZE_T, HGLOBAL)
    GlobalFree = _bind(_kernel32, "GlobalFree", HGLOBAL, HGLOBAL)
    GetCurrentProcess = _bind(_kernel32, "GetCurrentProcess", HANDLE)
    OpenProcess = _bind(_kernel32, "OpenProcess", HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    CloseHandle = _bind(_kernel32, "CloseHandle", wintypes.BOOL, HANDLE)

    OpenProcessToken = _bind(_advapi32, "OpenProcessToken", wintypes.BOOL,
                             HANDLE, wintypes.DWORD, ctypes.POINTER(HANDLE))
    GetTokenInformation = _bind(_advapi32, "GetTokenInformation", wintypes.BOOL,
                                HANDLE, ctypes.c_int, LPVOID, wintypes.DWORD,
                                ctypes.POINTER(wintypes.DWORD))
    GetSidSubAuthorityCount = _bind(_advapi32, "GetSidSubAuthorityCount",
                                    ctypes.POINTER(ctypes.c_ubyte), ctypes.c_void_p)
    GetSidSubAuthority = _bind(_advapi32, "GetSidSubAuthority",
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p, wintypes.DWORD)


# ── Pure helpers (no Win32 calls; tested on any OS) ──────────────────────────

def utf16_units(ch: str) -> list[int]:
    """UTF-16 code units for one character: two for anything above U+FFFF."""
    data = ch.encode("utf-16-le", "surrogatepass")
    return [int.from_bytes(data[i:i + 2], "little") for i in range(0, len(data), 2)]


def _key(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki.wVk = vk
    inp.ki.wScan = scan
    inp.ki.dwFlags = flags
    inp.ki.time = 0
    inp.ki.dwExtraInfo = INJECTED_MARKER
    return inp


def _vk_tap(vk: int) -> list[INPUT]:
    scan = _scan_code(vk)
    return [_key(vk, scan, 0), _key(vk, scan, KEYEVENTF_KEYUP)]


def _scan_code(vk: int) -> int:
    if MapVirtualKeyW is None:
        return 0
    try:
        return int(MapVirtualKeyW(vk, 0)) & 0xFFFF  # MAPVK_VK_TO_VSC
    except Exception:
        return 0


def _newline() -> list[INPUT]:
    """Shift+Enter: a line break in chat inputs (VS Code AI chats, Slack,
    browsers) where a plain Enter would send the message; editors and
    terminals treat it the same as Enter."""
    shift = _scan_code(VK_SHIFT)
    return [_key(VK_SHIFT, shift, 0), *_vk_tap(VK_RETURN), _key(VK_SHIFT, shift, KEYEVENTF_KEYUP)]


def text_to_events(text: str) -> list[list[INPUT]]:
    """Turn text into keystroke groups, one group per character.

    Each group must be sent in a single ``SendInput`` call, so a surrogate
    pair is never split across batches. ``\\r\\n``, ``\\r`` and ``\\n`` each
    become one Shift+Enter (a line break that won't submit chat inputs),
    and ``\\t`` becomes Tab. Any other character becomes Unicode key down/up events, one pair per UTF-16 unit.
    """
    groups: list[list[INPUT]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\r":
            groups.append(_newline())
            if i + 1 < n and text[i + 1] == "\n":
                i += 1
        elif ch == "\n":
            groups.append(_newline())
        elif ch == "\t":
            groups.append(_vk_tap(VK_TAB))
        else:
            group: list[INPUT] = []
            for unit in utf16_units(ch):
                group.append(_key(0, unit, KEYEVENTF_UNICODE))
                group.append(_key(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
            groups.append(group)
        i += 1
    return groups


def batch_events(groups: Iterable[list[INPUT]], max_events: int = 64) -> list[list[INPUT]]:
    """Pack groups into batches of at most *max_events* without splitting a group."""
    batches: list[list[INPUT]] = []
    current: list[INPUT] = []
    for group in groups:
        if current and len(current) + len(group) > max_events:
            batches.append(current)
            current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def _as_array(events: list[INPUT]):
    arr = (INPUT * len(events))()
    for i, ev in enumerate(events):
        arr[i] = ev
    return arr


# ── Clipboard ────────────────────────────────────────────────────────────────

@dataclass
class ClipboardSnapshot:
    """Raw bytes of every HGLOBAL format on the clipboard, in enumeration order."""
    formats: list[tuple[int, bytes]] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    partial: bool = False

    @property
    def empty(self) -> bool:
        return not self.formats

    def get(self, fmt: int) -> bytes | None:
        for f, data in self.formats:
            if f == fmt:
                return data
        return None


_format_cache: dict[str, int] = {}


def register_format(name: str) -> int:
    fmt = _format_cache.get(name)
    if fmt is None:
        fmt = int(RegisterClipboardFormatW(name))
        if not fmt:
            raise OSError(ctypes.get_last_error(), f"RegisterClipboardFormatW({name!r}) failed")
        _format_cache[name] = fmt
    return fmt


def format_name(fmt: int) -> str:
    if fmt < 0xC000:
        return f"#{fmt}"
    buf = ctypes.create_unicode_buffer(256)
    n = GetClipboardFormatNameW(fmt, buf, len(buf))
    return buf.value if n else f"#{fmt}"


class _Clipboard:
    """Context manager: open the clipboard with retries, owned by a hidden window.

    ``EmptyClipboard`` after ``OpenClipboard(NULL)`` leaves the clipboard with
    no owner, and the docs say ``SetClipboardData`` can then fail. So a
    message-only window owns the clipboard for the duration, and is destroyed
    on the same thread that created it.
    """

    def __init__(self, timeout: float = 1.0) -> None:
        self.timeout = timeout
        self.hwnd = None

    def __enter__(self) -> "_Clipboard":
        self.hwnd = CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0,
                                    HWND_MESSAGE, None, None, None)
        deadline = time.monotonic() + self.timeout
        delay = 0.005
        while True:
            if OpenClipboard(self.hwnd):
                return self
            err = ctypes.get_last_error()
            if time.monotonic() + delay > deadline:
                holder = GetOpenClipboardWindow()
                self._destroy()
                raise InjectionError(
                    "The clipboard is busy (another app is holding it). Try again."
                    if holder else f"Couldn't open the clipboard (error {err}).")
            time.sleep(delay)
            delay = min(delay * 2, 0.1)

    def __exit__(self, *exc) -> None:
        CloseClipboard()
        self._destroy()

    def _destroy(self) -> None:
        if self.hwnd:
            DestroyWindow(self.hwnd)
            self.hwnd = None


def _snapshot_open_clipboard() -> ClipboardSnapshot:
    """Copy every safe format. The clipboard must already be open."""
    snap = ClipboardSnapshot()
    skip_ids = set()
    for name in _SKIP_FORMAT_NAMES:
        try:
            skip_ids.add(register_format(name))
        except OSError:
            pass
    has_unicode = bool(IsClipboardFormatAvailable(CF_UNICODETEXT))
    total = 0
    started = time.monotonic()
    fmt = 0
    while True:
        fmt = int(EnumClipboardFormats(fmt))
        if not fmt:
            break
        if (fmt in _NON_HGLOBAL_FORMATS or fmt in skip_ids
                or CF_PRIVATEFIRST <= fmt <= CF_GDIOBJLAST
                # Windows synthesizes these from CF_UNICODETEXT on demand.
                or (has_unicode and fmt in (CF_TEXT, CF_OEMTEXT))):
            snap.skipped.append(fmt)
            continue
        if time.monotonic() - started > _SNAPSHOT_TIME_BUDGET_S:
            log.warning("clipboard snapshot: time budget exceeded, keeping %d formats", len(snap.formats))
            snap.partial = True
            break
        try:
            handle = GetClipboardData(fmt)
            if not handle:
                snap.skipped.append(fmt)
                continue
            size = int(GlobalSize(handle))
            if size == 0:
                snap.skipped.append(fmt)
                continue
            if total + size > _SNAPSHOT_MAX_BYTES:
                log.warning("clipboard snapshot: skipping %s (%d bytes, over size cap)", format_name(fmt), size)
                snap.skipped.append(fmt)
                snap.partial = True
                continue
            ptr = GlobalLock(handle)
            if not ptr:
                snap.skipped.append(fmt)
                continue
            try:
                data = ctypes.string_at(ptr, size)
            finally:
                GlobalUnlock(handle)
        except Exception:
            log.debug("clipboard snapshot: format %s failed", fmt, exc_info=True)
            snap.skipped.append(fmt)
            continue
        snap.formats.append((fmt, data))
        total += size
    return snap


def _put_hglobal(fmt: int, data: bytes) -> bool:
    """Copy *data* into a new HGLOBAL and hand it to the clipboard (must be open)."""
    hmem = GlobalAlloc(GMEM_MOVEABLE, max(len(data), 1))
    if not hmem:
        return False
    ptr = GlobalLock(hmem)
    if not ptr:
        GlobalFree(hmem)
        return False
    try:
        if data:
            ctypes.memmove(ptr, data, len(data))
        else:
            ctypes.memset(ptr, 0, 1)
    finally:
        GlobalUnlock(hmem)
    if not SetClipboardData(fmt, hmem):
        GlobalFree(hmem)  # ownership only moves to the system if the call succeeds
        return False
    return True


_DWORD_ZERO = (0).to_bytes(4, "little")


def _put_privacy_markers(existing: set[int] | None = None) -> None:
    """Keep the current clipboard out of Win+V history, cloud sync and clipboard monitors."""
    existing = existing or set()
    for name, payload in ((FMT_EXCLUDE_MONITOR, _DWORD_ZERO),
                          (FMT_CAN_INCLUDE_HISTORY, _DWORD_ZERO),
                          (FMT_CAN_UPLOAD_CLOUD, _DWORD_ZERO)):
        try:
            fmt = register_format(name)
            if fmt not in existing and not _put_hglobal(fmt, payload):
                log.debug("could not set %s (error %d)", name, ctypes.get_last_error())
        except OSError:
            log.debug("could not register %s", name, exc_info=True)


def _put_text_open_clipboard(text: str) -> None:
    data = (text + "\0").encode("utf-16-le", "surrogatepass")
    if not _put_hglobal(CF_UNICODETEXT, data):
        raise InjectionError(f"Couldn't put the text on the clipboard (error {ctypes.get_last_error()}).")
    _put_privacy_markers()


def _restore_open_clipboard(snap: ClipboardSnapshot) -> None:
    EmptyClipboard()
    failed = 0
    for fmt, data in snap.formats:
        if not _put_hglobal(fmt, data):
            failed += 1
    if snap.formats:
        # The original copy is already in Win+V history (if it was allowed),
        # so don't add the restored content a second time.
        _put_privacy_markers({f for f, _ in snap.formats})
    if failed:
        log.warning("clipboard restore: %d of %d formats failed", failed, len(snap.formats))


def snapshot_clipboard(timeout: float = 1.0) -> ClipboardSnapshot:
    """Open the clipboard, copy what it holds, and close it again."""
    with _Clipboard(timeout):
        return _snapshot_open_clipboard()


def restore_clipboard(snap: ClipboardSnapshot, timeout: float = 1.0) -> None:
    """Replace the clipboard contents with *snap* (empties it if *snap* is empty)."""
    with _Clipboard(timeout):
        _restore_open_clipboard(snap)


def set_clipboard_text(text: str, timeout: float = 1.0) -> int:
    """Put *text* on the clipboard, kept out of history. Returns the new sequence number."""
    with _Clipboard(timeout):
        EmptyClipboard()
        _put_text_open_clipboard(text)
    return int(GetClipboardSequenceNumber())


# ── Keyboard / foreground helpers ────────────────────────────────────────────

def _send(events: list[INPUT]) -> None:
    if not events:
        return
    arr = _as_array(events)
    sent = SendInput(len(events), arr, ctypes.sizeof(INPUT))
    if sent != len(events):
        err = ctypes.get_last_error()
        raise InjectionError(
            "Windows blocked the simulated keystrokes"
            + (" (access denied, possibly a secure desktop or an admin app)." if err == ERROR_ACCESS_DENIED
               else f" (SendInput sent {sent}/{len(events)}, error {err}).")
        )


def _held_modifiers() -> list[tuple[int, bool]]:
    return [(vk, ext) for vk, ext in _MODIFIERS if GetAsyncKeyState(vk) & 0x8000]


def release_modifiers(wait: float = 0.4) -> None:
    """Wait briefly for the user to let go of the hotkey modifiers, then force them up.

    With Alt still down, Ctrl+V becomes Ctrl+Alt+V. A synthetic Alt or Win
    release on its own would open the menu bar or the Start menu, so a
    harmless masking key is tapped first.
    """
    deadline = time.monotonic() + wait
    held = _held_modifiers()
    while held and time.monotonic() < deadline:
        time.sleep(0.01)
        held = _held_modifiers()
    if not held:
        return
    log.debug("forcing release of held modifiers: %s", [hex(vk) for vk, _ in held])
    events: list[INPUT] = []
    if any(vk in (VK_LMENU, VK_RMENU, VK_LWIN, VK_RWIN) for vk, _ in held):
        events += [_key(VK_MASK, 0, 0), _key(VK_MASK, 0, KEYEVENTF_KEYUP)]
    for vk, ext in held:
        events.append(_key(vk, _scan_code(vk), KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if ext else 0)))
    _send(events)


def _ctrl_v_events() -> list[INPUT]:
    ctrl_scan, v_scan = _scan_code(VK_CONTROL), _scan_code(VK_V)
    return [
        _key(VK_CONTROL, ctrl_scan, 0),
        _key(VK_V, v_scan, 0),
        _key(VK_V, v_scan, KEYEVENTF_KEYUP),
        _key(VK_CONTROL, ctrl_scan, KEYEVENTF_KEYUP),
    ]


def _token_integrity(token) -> int | None:
    needed = wintypes.DWORD(0)
    GetTokenInformation(token, TokenIntegrityLevel, None, 0, ctypes.byref(needed))
    if not needed.value:
        return None
    buf = ctypes.create_string_buffer(needed.value)
    if not GetTokenInformation(token, TokenIntegrityLevel, buf, needed, ctypes.byref(needed)):
        return None
    label = _TOKEN_MANDATORY_LABEL.from_buffer(buf)
    count = GetSidSubAuthorityCount(label.Sid).contents.value
    if not count:
        return None
    return int(GetSidSubAuthority(label.Sid, count - 1).contents.value)


def _process_integrity(process) -> tuple[int | None, int]:
    token = HANDLE()
    if not OpenProcessToken(process, TOKEN_QUERY, ctypes.byref(token)):
        return None, ctypes.get_last_error()
    try:
        return _token_integrity(token), 0
    finally:
        CloseHandle(token)


def foreground_blocked(hwnd=None) -> bool:
    """Best guess at whether UIPI will silently drop our input to the foreground window.

    True when the window's process runs at a higher integrity level than us
    (an app running as administrator while we aren't), or when we aren't
    elevated and aren't even allowed to read its token. Returns False
    whenever we can't tell.
    """
    try:
        hwnd = hwnd or GetForegroundWindow()
        if not hwnd:
            return False
        pid = wintypes.DWORD(0)
        GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return False
        ours, _ = _process_integrity(GetCurrentProcess())
        if ours is None:
            return False
        proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not proc:
            return False
        try:
            theirs, err = _process_integrity(proc)
        finally:
            CloseHandle(proc)
        if theirs is None:
            # 0x3000 = high integrity. A medium process can't read an elevated
            # process's token, so "access denied" is our signal.
            return err == ERROR_ACCESS_DENIED and ours < 0x3000
        return theirs > ours
    except Exception:
        log.debug("foreground elevation check failed", exc_info=True)
        return False


def _response_time(hwnd, timeout_ms: int = 500) -> float:
    """Round trip of a no-op message to *hwnd*, a rough measure of how busy it is."""
    if not hwnd:
        return 0.0
    result = ctypes.c_size_t(0)
    t0 = time.perf_counter()
    ok = SendMessageTimeoutW(hwnd, WM_NULL, 0, 0, SMTO_ABORTIFHUNG, timeout_ms, ctypes.byref(result))
    dt = time.perf_counter() - t0
    return dt if ok else timeout_ms / 1000.0


# ── Injector ─────────────────────────────────────────────────────────────────

class _PendingRestore:
    def __init__(self, snapshot: ClipboardSnapshot, seq: int, delay: float) -> None:
        self.snapshot = snapshot
        self.seq = seq
        self.delay = delay
        self.state = "waiting"           # waiting → running → done | cancelled
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


class TextInjector:
    """Delivers text to the focused window by Ctrl+V paste or by simulated typing.

    ``method`` ("paste" or "type") and ``restore_clipboard`` can be changed
    at any time. ``inject()`` raises :class:`InjectionError` when the text
    can't be delivered. Restoring the clipboard afterwards never raises.
    """

    #: Restore delay bounds (seconds). The actual delay grows with the
    #: target window's measured response time.
    restore_delay_min = 0.35
    restore_delay_max = 1.5
    #: Events per SendInput call, and the pause between calls, in type mode.
    type_batch = 64
    type_batch_pause = 0.004

    def __init__(self, method: str = "paste", restore_clipboard: bool = True) -> None:
        self.method = method
        self.restore_clipboard = restore_clipboard
        self._lock = threading.Lock()
        self._pending: _PendingRestore | None = None

    # -- public ---------------------------------------------------------------

    def inject(self, text: str) -> None:
        """Deliver *text* to the focused input. Returns quickly; any clipboard restore runs in the background."""
        if not text:
            return
        if sys.platform != "win32":
            raise InjectionError("Text injection is only supported on Windows.")
        with self._lock:
            inherited = self._take_over_pending()
            hwnd = GetForegroundWindow()
            if not hwnd:
                log.warning("inject: no foreground window; keystrokes may go nowhere")
            if foreground_blocked(hwnd):
                self._handle_blocked(text, inherited)
            if self.method == "type":
                if inherited is not None:
                    self._restore_now(inherited)
                self._type(text)
            else:
                self._paste(text, hwnd, inherited)

    def flush(self, timeout: float = 3.0) -> None:
        """Wait for a pending clipboard restore to finish. Call this before exiting."""
        with self._lock:
            pending = self._pending
            if pending is None:
                return
            pending.cancel.set()  # skip the remaining delay
            if pending.thread is not None:
                pending.thread.join(timeout)
            self._pending = None

    # -- paste ----------------------------------------------------------------

    def _paste(self, text: str, hwnd, inherited: ClipboardSnapshot | None) -> None:
        # A snapshot inherited from the previous injection is the user's real
        # clipboard: always put it back, even if restoring was just switched off.
        restore = self.restore_clipboard or inherited is not None
        snapshot: ClipboardSnapshot | None = inherited
        with _Clipboard():
            if restore and snapshot is None:
                try:
                    snapshot = _snapshot_open_clipboard()
                except Exception:
                    log.warning("clipboard snapshot failed; the clipboard won't be restored", exc_info=True)
                    snapshot = None
            if not EmptyClipboard():
                raise InjectionError(f"Couldn't clear the clipboard (error {ctypes.get_last_error()}).")
            _put_text_open_clipboard(text)
        seq = int(GetClipboardSequenceNumber())

        # If this raises, the transcript stays on the clipboard so the user can paste by hand.
        release_modifiers()
        _send(_ctrl_v_events())
        log.debug("inject: pasted %d chars", len(text))

        if restore and snapshot is not None:
            rtt = _response_time(hwnd)
            delay = min(self.restore_delay_max, max(self.restore_delay_min, self.restore_delay_min + 3 * rtt))
            self._schedule_restore(snapshot, seq, delay)

    def _schedule_restore(self, snapshot: ClipboardSnapshot, seq: int, delay: float) -> None:
        pending = _PendingRestore(snapshot, seq, delay)
        pending.thread = threading.Thread(target=self._restore_worker, args=(pending,),
                                          name="speakkkk-clipboard-restore", daemon=True)
        self._pending = pending
        pending.thread.start()

    def _restore_worker(self, pending: _PendingRestore) -> None:
        pending.cancel.wait(pending.delay)
        with pending.lock:
            if pending.state == "cancelled":
                return
            pending.state = "running"
        try:
            self._restore_if_unchanged(pending.snapshot, pending.seq)
        finally:
            with pending.lock:
                pending.state = "done"

    def _restore_if_unchanged(self, snapshot: ClipboardSnapshot, seq: int) -> None:
        try:
            now = int(GetClipboardSequenceNumber())
            if now != seq:
                log.info("clipboard changed since paste (seq %d -> %d); not restoring", seq, now)
                return
            with _Clipboard():
                # Check again now that we hold the clipboard.
                if int(GetClipboardSequenceNumber()) != seq:
                    log.info("clipboard changed during restore; not restoring")
                    return
                _restore_open_clipboard(snapshot)
            log.debug("clipboard restored (%d formats)", len(snapshot.formats))
        except Exception:
            log.warning("clipboard restore failed", exc_info=True)

    def _restore_now(self, snapshot: ClipboardSnapshot) -> None:
        self._restore_if_unchanged(snapshot, int(GetClipboardSequenceNumber()))

    def _take_over_pending(self) -> ClipboardSnapshot | None:
        """Deal with the previous injection's pending restore.

        If it's still waiting and the clipboard still holds our last
        transcript, cancel it and return its snapshot (the user's real
        clipboard) so this injection restores that instead. If it's already
        running, wait for it to finish.
        """
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        with pending.lock:
            if pending.state == "waiting":
                pending.state = "cancelled"
                pending.cancel.set()
                if int(GetClipboardSequenceNumber()) == pending.seq:
                    return pending.snapshot
                return None
        if pending.thread is not None:
            pending.thread.join(3.0)
        return None

    def _handle_blocked(self, text: str, inherited: ClipboardSnapshot | None) -> None:
        msg = "Can't type into an app running as administrator."
        if self.method != "type":
            try:
                # Leave the transcript on the clipboard: the user's own Ctrl+V isn't blocked.
                set_clipboard_text(text)
                msg += " The text is on your clipboard; press Ctrl+V."
            except Exception:
                log.debug("could not leave text on the clipboard", exc_info=True)
        elif inherited is not None:
            self._restore_now(inherited)
        log.warning("inject: foreground window is elevated (UIPI would drop input)")
        raise InjectionError(msg)

    # -- type -----------------------------------------------------------------

    def _type(self, text: str) -> None:
        release_modifiers()
        batches = batch_events(text_to_events(text), self.type_batch)
        for i, batch in enumerate(batches):
            _send(batch)
            if i + 1 < len(batches):
                time.sleep(self.type_batch_pause)
        log.debug("inject: typed %d chars in %d batches", len(text), len(batches))
