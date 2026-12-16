"""Local web server behind the speakkkk settings & history window.

A stdlib ``ThreadingHTTPServer`` bound to ``127.0.0.1`` on an ephemeral port
serves the static app in ``web/`` plus a small JSON API. The window itself is
Microsoft Edge (or Chrome) in ``--app`` mode with its own profile, so it looks
like a native window and never touches the user's browsing profile.

Security model
--------------
* every ``/api/*`` call needs the per-process random token
  (``X-Speakkkk-Token`` header; the page reads it once from ``?t=`` and then
  strips it from the address bar);
* the ``Host`` header must be ``127.0.0.1:PORT`` or ``localhost:PORT``
  (defeats DNS rebinding), and a present ``Origin`` must be ours;
* no CORS headers at all; POST bodies must be ``application/json``;
* strict CSP on every response; static files are served from an allow-list of
  extensions under ``web/`` only, with traversal checks.

The live channel (``GET /api/events``) is Server-Sent Events, read by the page
with ``fetch`` streaming so the token can stay in a header.
"""

from __future__ import annotations

import ctypes
import hmac
import json
import logging
import os
import queue
import secrets
import select
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from speakkkk.config import (
    DEVICES,
    INJECT_METHODS,
    MODELS,
    MODES,
    OVERLAY_POSITIONS,
    THEMES,
    Config,
    ConfigStore,
    cache_dir,
)

try:  # pragma: no cover - trivial
    from speakkkk import __version__ as _PKG_VERSION
except Exception:  # pragma: no cover
    _PKG_VERSION = "0.0.0"

log = logging.getLogger(__name__)

WEB_ROOT = (Path(__file__).resolve().parent / "web").resolve()

PAGES = ("general", "dictation", "text", "history", "about")
_PAGE_ALIASES = {"settings": "general", "": "general"}

# Actions the page may invoke (intersected with what the app actually supplies).
ALLOWED_ACTIONS = frozenset({
    "toggle",
    "reload_model",
    "copy_text",
    "paste_text",
    "open_config_folder",
    "list_input_devices",
    "test_sound",
})

COMPUTE_TYPES = ("auto", "int8", "int8_float16", "float16", "float32")

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
}

CSP = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "manifest-src 'self'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)

_COMMON_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
}

MAX_BODY = 1 << 20  # 1 MiB
STATUS_POLL_S = 0.3
HISTORY_POLL_EVERY = 3      # × STATUS_POLL_S
HEARTBEAT_S = 5.0
DEVICE_CACHE_S = 5.0
WINDOW_SIZE = (980, 700)
WINDOW_TITLE = "speakkkk"   # must match <title> in web/index.html


def normalize_page(page: str | None) -> str:
    page = (page or "").strip().lower().lstrip("#")
    page = _PAGE_ALIASES.get(page, page)
    return page if page in PAGES else "general"


# ── Config validation ────────────────────────────────────────────────────────

_DEFAULTS = Config().to_dict()
_ENUMS: dict[str, tuple[str, ...]] = {
    "mode": MODES,
    "device": DEVICES,
    "inject_method": INJECT_METHODS,
    "overlay_position": OVERLAY_POSITIONS,
    "theme": THEMES,
    "compute_type": COMPUTE_TYPES,
}
_INT_RANGES = {
    "max_record_seconds": (5, 3600),
    "history_size": (0, 100_000),
    "cpu_threads": (0, 256),
}
_NON_EMPTY = {"hotkey", "model", "language"}


class ValidationError(ValueError):
    """A human-readable problem with a config change (→ HTTP 400)."""


def validate_changes(changes: dict[str, Any]) -> dict[str, Any]:
    """Type/range-check a ``{key: value}`` change set and normalise it.

    Raises :class:`KeyError` for unknown keys and :class:`ValidationError`
    for bad values, so the UI can show a precise message instead of the store
    silently sanitising garbage.
    """
    if not isinstance(changes, dict) or not changes:
        raise ValidationError("No changes given.")
    out: dict[str, Any] = {}
    for key, value in changes.items():
        if key not in _DEFAULTS:
            raise KeyError(f"unknown config keys: [{key!r}]")
        default = _DEFAULTS[key]
        if key == "input_device":
            if value is not None and not isinstance(value, str):
                raise ValidationError("Input device must be a name or null.")
            out[key] = (value or "").strip() or None
            continue
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValidationError(f"'{key}' must be true or false.")
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValidationError(f"'{key}' must be a number.")
            value = int(value)
            lo, hi = _INT_RANGES.get(key, (-(2**31), 2**31))
            if not lo <= value <= hi:
                raise ValidationError(f"'{key}' must be between {lo} and {hi}.")
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValidationError(f"'{key}' must be text.")
            value = value.strip()
            if key in _NON_EMPTY and not value:
                raise ValidationError(f"'{key}' can't be empty.")
            if key in _ENUMS and value not in _ENUMS[key]:
                raise ValidationError(f"'{key}' must be one of: {', '.join(_ENUMS[key])}.")
            if key == "hotkey":
                value = _validate_hotkey(value)
        elif isinstance(default, list):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValidationError(f"'{key}' must be a list of words.")
            seen: set[str] = set()
            cleaned: list[str] = []
            for v in value:
                v = " ".join(v.split())
                if v and v.casefold() not in seen and len(v) <= 100:
                    seen.add(v.casefold())
                    cleaned.append(v)
            if len(cleaned) > 1000:
                raise ValidationError("Too many vocabulary entries (max 1000).")
            value = cleaned
        elif isinstance(default, dict):
            if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()
            ):
                raise ValidationError(f"'{key}' must map text to text.")
            cleaned_map: dict[str, str] = {}
            for k, v in value.items():
                k = " ".join(k.split())
                if k:
                    cleaned_map[k] = v
            if len(cleaned_map) > 1000:
                raise ValidationError("Too many replacements (max 1000).")
            value = cleaned_map
        out[key] = value
    return out


def _validate_hotkey(value: str) -> str:
    value = value.lower()
    parts = [p.strip() for p in value.split("+")]
    if not parts or any(not p or len(p) > 24 for p in parts):
        raise ValidationError("That shortcut doesn't look right.")
    value = "+".join(parts)
    try:  # the app's own parser gives the best messages ("Esc is reserved…")
        from speakkkk import hotkeys as _hotkeys
        value = _hotkeys.parse_hotkey(value)[0]
    except ValueError as exc:
        raise ValidationError(str(exc)) from None
    except Exception:  # keyboard backend unavailable: keep the basic check
        pass
    return value


# ── Event hub ────────────────────────────────────────────────────────────────

class _EventHub:
    """Fan-out of (event, json) tuples to connected SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=512)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._clients)

    def publish(self, event: str, data: Any) -> None:
        payload = json.dumps(data, default=str, separators=(",", ":"))
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait((event, payload))
            except queue.Full:  # a stuck client must not block the app
                pass

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass


# ── HTTP plumbing ────────────────────────────────────────────────────────────

class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    ui: "SettingsUI"


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = "speakkkk"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # -- dispatch ---------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def _method_not_allowed(self) -> None:
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed."}, extra={"Allow": "GET, POST"})

    do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _method_not_allowed  # noqa: N815

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        log.debug("ui %s - %s", self.address_string(), fmt % args)

    def _dispatch(self, method: str) -> None:
        ui = self.server.ui
        try:
            if not self._host_ok():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host."})
                return
            parts = urlsplit(self.path)
            path = parts.path
            if path.startswith("/api/"):
                self._dispatch_api(ui, method, path, parse_qs(parts.query))
            elif method == "GET":
                self._serve_static(path)
            else:
                self._method_not_allowed()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:  # pragma: no cover - defensive
            log.exception("ui: request failed: %s %s", method, self.path)
            try:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal error."})
            except Exception:
                pass

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return host in self.server.ui._allowed_hosts()

    def _dispatch_api(self, ui: "SettingsUI", method: str, path: str, query: dict[str, list[str]]) -> None:
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in ui._allowed_origins():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden origin."})
            return
        token = self.headers.get("X-Speakkkk-Token")
        if not token:
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Missing token."})
            return
        if not hmac.compare_digest(token.encode("utf-8", "replace"), ui._token.encode()):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Bad token."})
            return

        route = _ROUTES.get(path)
        if route is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        want, fn = route
        if method != want:
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed."}, extra={"Allow": want})
            return
        body: dict[str, Any] = {}
        if method == "POST":
            parsed = self._read_json()
            if parsed is None:
                return
            body = parsed
        fn(self, ui, query, body)

    def _read_json(self) -> dict[str, Any] | None:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected application/json."})
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Body too large."})
            return None
        raw = self.rfile.read(length) if length else b""
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON."})
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected a JSON object."})
            return None
        return data

    # -- responses --------------------------------------------------------------

    def _send_bytes(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in _COMMON_HEADERS.items():
            self.send_header(k, v)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, obj: Any, extra: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, default=str, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", extra)

    def _serve_static(self, path: str) -> None:
        rel = unquote(path).lstrip("/") or "index.html"
        bad = (
            "\\" in rel
            or "\x00" in rel
            or ":" in rel
            or any(seg in ("", ".", "..") or seg.startswith(".") for seg in rel.split("/"))
        )
        target = None if bad else (WEB_ROOT / rel).resolve()
        ctype = _STATIC_TYPES.get(target.suffix.lower()) if target else None
        if target is None or ctype is None or not target.is_relative_to(WEB_ROOT) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype)

    # -- SSE --------------------------------------------------------------------

    def _stream_events(self, ui: "SettingsUI") -> None:
        q = ui._hub.subscribe()
        self.close_connection = True
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            for k, v in _COMMON_HEADERS.items():
                self.send_header(k, v)
            self.end_headers()
            self._sse("hello", json.dumps({"status": ui._status()}, default=str))
            pending = ui._take_pending_page()
            if pending:
                self._sse("navigate", json.dumps({"page": pending, "nonce": None}))
            last_write = time.monotonic()
            while not ui._stopping.is_set():
                try:
                    item = q.get(timeout=0.4)
                except queue.Empty:
                    if self._peer_closed():
                        break
                    if time.monotonic() - last_write >= HEARTBEAT_S:
                        self.wfile.write(b": ping\n\n")
                        last_write = time.monotonic()
                    continue
                last_write = time.monotonic()
                if item is None:
                    break
                self._sse(*item)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            ui._hub.unsubscribe(q)

    def _peer_closed(self) -> bool:
        """True once the client has hung up (window closed) — noticed within ~0.4 s."""
        sock = self.connection
        try:
            readable, _, _ = select.select([sock], [], [], 0)
            if not readable:
                return False
            return sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _sse(self, event: str, payload: str) -> None:
        self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode("utf-8"))


# ── API routes ───────────────────────────────────────────────────────────────

def _api_state(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    h._send_json(HTTPStatus.OK, ui._state())


def _api_config(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    changes = body.get("changes")
    try:
        clean = validate_changes(changes)  # type: ignore[arg-type]
        changed = ui.store.update(**clean)
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        h._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown setting: {msg}"})
        return
    except (ValidationError, TypeError, ValueError) as exc:
        h._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc) or "Invalid value."})
        return
    h._send_json(HTTPStatus.OK, {"config": ui.store.cfg.to_dict(), "changed": sorted(changed)})


def _api_history(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    try:
        limit = int((query.get("limit") or ["200"])[0])
    except ValueError:
        limit = 200
    limit = max(1, min(limit, 5000))
    q = (query.get("q") or [""])[0].strip()
    h._send_json(HTTPStatus.OK, ui._history_payload(limit, q))


def _api_history_delete(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    entry_id = body.get("id")
    if not isinstance(entry_id, str) or not entry_id:
        h._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing entry id."})
        return
    if ui.history is not None:
        ui.history.delete(entry_id)
    ui._history_changed()
    h._send_json(HTTPStatus.OK, {"ok": True, "stats": ui._history_stats()})


def _api_history_clear(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    if ui.history is not None:
        ui.history.clear()
    ui._history_changed()
    h._send_json(HTTPStatus.OK, {"ok": True, "stats": ui._history_stats()})


def _api_action(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    name = body.get("name")
    args = body.get("args", [])
    if not isinstance(name, str) or name not in ALLOWED_ACTIONS:
        h._send_json(HTTPStatus.FORBIDDEN, {"error": "Action not allowed."})
        return
    if not isinstance(args, list):
        h._send_json(HTTPStatus.BAD_REQUEST, {"error": "'args' must be a list."})
        return
    fn = ui.actions.get(name)
    if not callable(fn):
        h._send_json(HTTPStatus.NOT_FOUND, {"error": f"'{name}' isn't available."})
        return
    try:
        result = ui._run_action(name, fn, args)
    except Exception as exc:
        log.exception("ui: action %s failed", name)
        h._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc) or exc.__class__.__name__})
        return
    try:
        json.dumps(result)
    except (TypeError, ValueError):
        result = None
    h._send_json(HTTPStatus.OK, {"ok": True, "result": result})


def _api_ack(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    nonce = body.get("nonce")
    if isinstance(nonce, str):
        ui._ack(nonce)
    h._send_json(HTTPStatus.OK, {"ok": True})


def _api_events(h: _Handler, ui: "SettingsUI", query: dict, body: dict) -> None:
    h._stream_events(ui)


_ROUTES: dict[str, tuple[str, Callable[..., None]]] = {
    "/api/state": ("GET", _api_state),
    "/api/config": ("POST", _api_config),
    "/api/history": ("GET", _api_history),
    "/api/history/delete": ("POST", _api_history_delete),
    "/api/history/clear": ("POST", _api_history_clear),
    "/api/action": ("POST", _api_action),
    "/api/ack": ("POST", _api_ack),
    "/api/events": ("GET", _api_events),
}


# ── The public object ────────────────────────────────────────────────────────

_UNSET = object()


class SettingsUI:
    """Owns the local server and the app window.

    ``open()`` is idempotent and non-blocking: if a window is already connected
    it is told to navigate and brought to the front, otherwise a new window is
    launched. ``close()`` closes the window and stops the server (``open()``
    starts it again lazily).
    """

    def __init__(self, store: ConfigStore, history: Any,
                 get_status: Callable[[], dict], actions: dict[str, Callable[..., Any]]) -> None:
        self.store = store
        self.history = history
        self.get_status = get_status
        self.actions = dict(actions or {})

        self._token = secrets.token_urlsafe(24)
        self._lock = threading.RLock()
        self._open_lock = threading.Lock()
        self._hub = _EventHub()
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None
        self._watcher: threading.Thread | None = None
        self._stopping = threading.Event()
        self._unsubscribe: Callable[[], None] | None = None
        self._port = 0
        self._proc: subprocess.Popen | None = None
        self._last_launch = 0.0
        self._pending_page: str | None = None
        self._acks: dict[str, threading.Event] = {}
        self._dev_cache: tuple[float, list[str]] | None = None

    # -- public API -------------------------------------------------------------

    def open(self, page: str = "settings") -> None:
        """Show the window on ``page`` ("settings" | "history" | "about" | a sub-page)."""
        page = normalize_page(page)
        self.start()
        threading.Thread(target=self._open_worker, args=(page,), name="speakkkk-ui-open", daemon=True).start()

    def close(self) -> None:
        """Close the window (gracefully, then forcibly) and stop the server."""
        with self._lock:
            server = self._server
            if server is None:
                return
            self._hub.publish("close", {})
        deadline = time.monotonic() + 1.5
        while self._hub.count and time.monotonic() < deadline:
            time.sleep(0.05)
        proc = self._proc
        if proc is not None and proc.poll() is None and self._hub.count:
            try:  # last resort; normally the page closes itself
                proc.terminate()
            except OSError:
                pass
        with self._lock:
            self._stopping.set()
            self._hub.close_all()
            if self._unsubscribe:
                self._unsubscribe()
                self._unsubscribe = None
            try:
                server.shutdown()
                server.server_close()
            except Exception:  # pragma: no cover
                log.exception("ui: server shutdown failed")
            self._server = None
            self._thread = None
            self._watcher = None
            self._proc = None
            self._port = 0

    def start(self) -> str:
        """Start the server if needed (no window). Returns the base URL."""
        with self._lock:
            if self._server is None:
                self._stopping.clear()
                server = _Server(("127.0.0.1", 0), _Handler)
                server.ui = self
                self._server = server
                self._port = server.server_address[1]
                self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25},
                                                name="speakkkk-ui-http", daemon=True)
                self._thread.start()
                self._watcher = threading.Thread(target=self._watch, name="speakkkk-ui-watch", daemon=True)
                self._watcher.start()
                self._unsubscribe = self.store.subscribe(self._on_config)
                log.info("ui: serving on http://127.0.0.1:%d", self._port)
            return f"http://127.0.0.1:{self._port}"

    @property
    def port(self) -> int:
        return self._port

    @property
    def token(self) -> str:
        return self._token

    @property
    def is_running(self) -> bool:
        return self._server is not None

    @property
    def window_connected(self) -> bool:
        return self._hub.count > 0

    def url(self, page: str = "settings") -> str:
        """The launch URL (with token) for ``page``; starts the server if needed."""
        base = self.start()
        return f"{base}/?t={self._token}#{normalize_page(page)}"

    # -- window management ------------------------------------------------------

    def _open_worker(self, page: str) -> None:
        with self._open_lock:
            try:
                if self._hub.count:
                    nonce = secrets.token_hex(8)
                    ev = threading.Event()
                    self._acks[nonce] = ev
                    self._hub.publish("navigate", {"page": page, "nonce": nonce})
                    acked = ev.wait(1.2)
                    self._acks.pop(nonce, None)
                    if acked:
                        _focus_window(WINDOW_TITLE)
                        return
                # A window was launched moments ago and is still loading: let it
                # pick the page up when it connects instead of spawning another.
                proc = self._proc
                if proc is not None and proc.poll() is None and time.monotonic() - self._last_launch < 6:
                    self._pending_page = page
                    return
                self._launch(page)
            except Exception:
                log.exception("ui: open failed")

    def _launch(self, page: str) -> None:
        url = self.url(page)
        browser = find_browser()
        self._last_launch = time.monotonic()
        if browser:
            args = browser_args(browser, url, cache_dir() / "edge-profile")
            try:
                self._proc = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                return
            except OSError:
                log.exception("ui: could not launch %s", browser)
        self._proc = None
        webbrowser.open(url)

    def _take_pending_page(self) -> str | None:
        page, self._pending_page = self._pending_page, None
        return page

    def _ack(self, nonce: str) -> None:
        ev = self._acks.get(nonce)
        if ev is not None:
            ev.set()

    # -- data -------------------------------------------------------------------

    def _allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self._port}", f"localhost:{self._port}"}

    def _allowed_origins(self) -> set[str]:
        return {f"http://{h}" for h in self._allowed_hosts()}

    def _status(self) -> dict[str, Any]:
        base = {"state": "idle", "model": "", "device": "", "compute_type": "",
                "model_loaded": False, "version": _PKG_VERSION, "message": None}
        try:
            st = self.get_status() or {}
            if isinstance(st, dict):
                base.update(st)
        except Exception as exc:  # status must never break the UI
            base.update(state="error", message=str(exc))
        return base

    def _input_devices(self, refresh: bool = False) -> list[str]:
        now = time.monotonic()
        cache = self._dev_cache
        if not refresh and cache and now - cache[0] < DEVICE_CACHE_S:
            return cache[1]
        fn = self.actions.get("list_input_devices")
        devices: list[str] = []
        if callable(fn):
            try:
                devices = [str(d) for d in (fn() or [])]
            except Exception:
                log.exception("ui: list_input_devices failed")
                devices = cache[1] if cache else []
        self._dev_cache = (now, devices)
        return devices

    def _state(self) -> dict[str, Any]:
        status = self._status()
        return {
            "config": self.store.cfg.to_dict(),
            "status": status,
            "models": MODELS,
            "choices": {
                "modes": list(MODES),
                "devices": list(DEVICES),
                "inject_methods": list(INJECT_METHODS),
                "overlay_positions": list(OVERLAY_POSITIONS),
                "themes": list(THEMES),
                "compute_types": list(COMPUTE_TYPES),
            },
            "input_devices": self._input_devices(),
            "actions": sorted(n for n in ALLOWED_ACTIONS if callable(self.actions.get(n))),
            "version": status.get("version") or _PKG_VERSION,
            "platform": sys.platform,
        }

    def _history_stats(self) -> dict[str, Any]:
        empty = {"count": 0, "words": 0, "audio_seconds": 0.0, "avg_latency_s": 0.0, "words_today": 0}
        if self.history is None:
            return empty
        try:
            return {**empty, **(self.history.stats() or {})}
        except Exception:
            log.exception("ui: history.stats failed")
            return empty

    def _history_payload(self, limit: int, q: str) -> dict[str, Any]:
        items: list[dict] = []
        total = 0
        if self.history is not None:
            try:
                all_items = self.history.items() or []
            except Exception:
                log.exception("ui: history.items failed")
                all_items = []
            if q:
                needle = q.casefold()
                all_items = [e for e in all_items if needle in str(e.get("text", "")).casefold()]
            total = len(all_items)
            items = all_items[:limit]
        return {"items": items, "total": total, "query": q, "stats": self._history_stats()}

    def _history_changed(self) -> None:
        self._hub.publish("history", {"last_id": self._history_last_id()})

    def _history_last_id(self) -> Any:
        if self.history is None:
            return None
        try:
            last = self.history.last()
        except Exception:
            return None
        return last.get("id") if isinstance(last, dict) else None

    def _run_action(self, name: str, fn: Callable[..., Any], args: list[Any]) -> Any:
        if name == "list_input_devices":
            return self._input_devices(refresh=True)
        if name == "paste_text":
            # The settings window has focus; step aside so the paste lands in
            # the app the user was in before.
            if _minimize_window(WINDOW_TITLE):
                time.sleep(0.35)
        return fn(*args)

    # -- background -------------------------------------------------------------

    def _on_config(self, cfg: Config, changed: set[str]) -> None:
        self._hub.publish("config", {"config": cfg.to_dict(), "changed": sorted(changed)})

    def _watch(self) -> None:
        last_status: Any = _UNSET
        last_hist: Any = _UNSET
        tick = 0
        while not self._stopping.wait(STATUS_POLL_S):
            if not self._hub.count:
                last_status = last_hist = _UNSET
                continue
            try:
                st = self._status()
                if st != last_status:
                    if last_status is not _UNSET:
                        self._hub.publish("status", st)
                    last_status = st
                tick += 1
                if last_hist is _UNSET or tick % HISTORY_POLL_EVERY == 0:
                    hid = self._history_last_id()
                    if hid != last_hist:
                        if last_hist is not _UNSET:
                            self._hub.publish("history", {"last_id": hid})
                        last_hist = hid
            except Exception:  # pragma: no cover - defensive
                log.exception("ui: watcher iteration failed")


# ── Browser discovery & launch ───────────────────────────────────────────────

def _app_path_from_registry(exe: str) -> str | None:
    try:
        import winreg
    except ImportError:  # pragma: no cover - non-Windows
        return None
    sub = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, sub) as key:
                value, _ = winreg.QueryValueEx(key, None)
                if value and Path(value).is_file():
                    return str(value)
        except OSError:
            continue
    return None


def find_browser() -> str | None:
    """Path to msedge.exe, else chrome.exe, else None."""
    env = os.environ
    roots = [env.get("ProgramFiles(x86)"), env.get("ProgramFiles"), env.get("LOCALAPPDATA")]
    for rel, exe in ((r"Microsoft\Edge\Application", "msedge.exe"), (r"Google\Chrome\Application", "chrome.exe")):
        for root in roots:
            if root:
                p = Path(root) / rel / exe
                if p.is_file():
                    return str(p)
        found = _app_path_from_registry(exe)
        if found:
            return found
    return None


def _work_area_dips() -> tuple[int, int, int, int] | None:
    """Primary monitor work area (left, top, right, bottom) in DIPs."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        rect = wintypes.RECT()
        if not user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
            return None
        scale = 1.0
        if user32.IsProcessDPIAware():
            try:
                scale = user32.GetDpiForSystem() / 96.0
            except AttributeError:
                scale = 1.0
        return tuple(int(v / scale) for v in (rect.left, rect.top, rect.right, rect.bottom))  # type: ignore[return-value]
    except Exception:
        return None


def browser_args(exe: str, url: str, profile_dir: Path) -> list[str]:
    w, h = WINDOW_SIZE
    args = [
        exe,
        f"--app={url}",
        f"--window-size={w},{h}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-mode",
        "--disable-sync",
        "--disable-extensions",
        "--disable-default-apps",
        "--disable-component-update",
        "--hide-crash-restore-bubble",
        "--disable-session-crashed-bubble",
        "--disable-features=Translate,msEdgeSidebarV2,msHubApps,msImplicitSignin,msEdgeShopping,"
        "EdgeCollections,msUndersideButton,AutofillServerCommunication,MediaRouter",
    ]
    area = _work_area_dips()
    if area:
        left, top, right, bottom = area
        x = left + max(0, (right - left - w) // 2)
        y = top + max(0, (bottom - top - h) // 2)
        args.insert(3, f"--window-position={x},{y}")
    return args


# ── Win32 window helpers (best effort) ───────────────────────────────────────

def _find_windows(title: str) -> list[int]:
    if sys.platform != "win32":
        return []
    try:
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        found: list[int] = []
        proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def cb(hwnd: int, _lp: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            cls = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, cls, 64)
            if not cls.value.startswith("Chrome_WidgetWin"):
                return True
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            if buf.value.strip() == title:
                found.append(hwnd)
            return True

        user32.EnumWindows(proc_type(cb), 0)
        return found
    except Exception:
        return []


def _focus_window(title: str) -> bool:
    hwnds = _find_windows(title)
    if not hwnds:
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = hwnds[0]
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        if not user32.SetForegroundWindow(hwnd):
            # Foreground lock: a synthetic Alt tap lets us take focus.
            user32.keybd_event(0x12, 0, 0, 0)
            user32.keybd_event(0x12, 0, 2, 0)
            user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
        return True
    except Exception:
        return False


def _minimize_window(title: str) -> bool:
    hwnds = _find_windows(title)
    try:
        for hwnd in hwnds:
            ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE (activates the next window)
    except Exception:
        return False
    return bool(hwnds)
