"""One speakkkk per user session.

The first instance owns the named mutex ``Local\\speakkkk-singleton`` and waits
on a named event. A second launch finds the mutex, sets the event (asking the
running instance to open its settings window) and exits.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from typing import Callable

log = logging.getLogger(__name__)

MUTEX_NAME = "Local\\speakkkk-singleton"
EVENT_NAME = "Local\\speakkkk-show-settings"

_ERROR_ALREADY_EXISTS = 183
_WAIT_OBJECT_0 = 0x00000000
_EVENT_MODIFY_STATE = 0x0002
_MB_OK_INFO_TOPMOST = 0x00000040 | 0x00040000 | 0x00010000  # ICONINFORMATION | TOPMOST | SETFOREGROUND


def _kernel32() -> ctypes.WinDLL:
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    k.CreateMutexW.restype = wintypes.HANDLE
    k.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k.CreateEventW.restype = wintypes.HANDLE
    k.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k.OpenEventW.restype = wintypes.HANDLE
    k.SetEvent.argtypes = [wintypes.HANDLE]
    k.SetEvent.restype = wintypes.BOOL
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    k.ReleaseMutex.argtypes = [wintypes.HANDLE]
    k.ReleaseMutex.restype = wintypes.BOOL
    return k


class SingleInstance:
    def __init__(self, mutex_name: str = MUTEX_NAME, event_name: str = EVENT_NAME) -> None:
        self._mutex_name = mutex_name
        self._event_name = event_name
        self._mutex: int | None = None
        self._event: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def acquire(self) -> bool:
        """True if we are the only instance (keep the object alive while running)."""
        if sys.platform != "win32":
            return True
        k = _kernel32()
        handle = k.CreateMutexW(None, False, self._mutex_name)
        err = ctypes.get_last_error()
        if not handle:
            log.warning("CreateMutexW failed (%s); continuing without single-instance guard", err)
            return True
        if err == _ERROR_ALREADY_EXISTS:
            k.CloseHandle(handle)
            return False
        self._mutex = handle
        return True

    def listen(self, on_signal: Callable[[], None]) -> None:
        """Call ``on_signal`` (on a background thread) whenever another launch pings us."""
        if sys.platform != "win32" or self._thread is not None:
            return
        k = _kernel32()
        event = k.CreateEventW(None, False, False, self._event_name)  # auto-reset
        if not event:
            log.warning("CreateEventW failed (%s)", ctypes.get_last_error())
            return
        self._event = event

        def loop() -> None:
            while not self._stop.is_set():
                if k.WaitForSingleObject(event, 500) == _WAIT_OBJECT_0 and not self._stop.is_set():
                    log.info("another launch asked us to show settings")
                    try:
                        on_signal()
                    except Exception:
                        log.exception("single-instance signal handler failed")

        self._thread = threading.Thread(target=loop, name="speakkkk-instance", daemon=True)
        self._thread.start()

    def signal_running(self) -> bool:
        """Ask the already-running instance to open its window. True if delivered."""
        if sys.platform != "win32":
            return False
        k = _kernel32()
        event = k.OpenEventW(_EVENT_MODIFY_STATE, False, self._event_name)
        if not event:
            return False
        try:
            return bool(k.SetEvent(event))
        finally:
            k.CloseHandle(event)

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if sys.platform != "win32":
            return
        k = _kernel32()
        if self._event:
            k.CloseHandle(self._event)
            self._event = None
        if self._mutex:
            k.CloseHandle(self._mutex)
            self._mutex = None


def show_already_running_message() -> None:
    """Fallback when the running instance couldn't be signalled."""
    text = "speakkkk is already running. Look for its icon in the system tray."
    try:
        user32 = ctypes.WinDLL("user32")
        user32.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
        user32.MessageBoxW.restype = ctypes.c_int
        user32.MessageBoxW(None, text, "speakkkk", _MB_OK_INFO_TOPMOST)
    except Exception:
        if sys.stderr is not None:
            print(text, file=sys.stderr)
