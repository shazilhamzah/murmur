"""Tests for the settings/history web UI server (speakkkk.ui)."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path

import pytest

from speakkkk.config import Config, ConfigStore
from speakkkk.ui import SettingsUI
from speakkkk.ui import server as ui_server


class FakeHistory:
    def __init__(self) -> None:
        self._items = [
            {"id": "c", "ts": "2026-12-16T10:02:00", "text": "Refactor the auth middleware", "words": 4,
             "duration_s": 2.0, "latency_s": 0.4, "model": "tiny.en"},
            {"id": "b", "ts": "2026-12-16T10:01:00", "text": "Push the design review to Thursday", "words": 6,
             "duration_s": 3.0, "latency_s": 0.5, "model": "tiny.en"},
            {"id": "a", "ts": "2026-12-15T09:00:00", "text": "hello world from the AUTH team", "words": 6,
             "duration_s": 1.0, "latency_s": 0.6, "model": "base.en"},
        ]
        self.max_items = 500

    def add(self, text, *, duration_s, latency_s, model):
        e = {"id": f"n{len(self._items)}", "ts": "2026-12-16T11:00:00", "text": text, "words": len(text.split()),
             "duration_s": duration_s, "latency_s": latency_s, "model": model}
        self._items.insert(0, e)
        return e

    def items(self, limit=None):
        return list(self._items if limit is None else self._items[:limit])

    def last(self):
        return self._items[0] if self._items else None

    def delete(self, entry_id):
        self._items = [e for e in self._items if e["id"] != entry_id]

    def clear(self):
        self._items = []

    def stats(self):
        n = len(self._items)
        return {"count": n, "words": sum(e["words"] for e in self._items), "audio_seconds": 0.0,
                "avg_latency_s": (sum(e["latency_s"] for e in self._items) / n) if n else 0.0, "words_today": 10}


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SPEAKKKK_HOME", str(tmp_path))
    store = ConfigStore(Config(), tmp_path / "config.json")
    history = FakeHistory()
    status = {"state": "idle", "model": "tiny.en", "device": "cpu", "compute_type": "int8",
              "model_loaded": True, "version": "9.9.9", "message": None}
    calls: list[tuple] = []

    def rec(name):
        def fn(*args):
            calls.append((name, args))
            return f"{name}-ok"
        return fn

    actions = {
        "toggle": rec("toggle"),
        "copy_text": rec("copy_text"),
        "test_sound": rec("test_sound"),
        "list_input_devices": lambda: ["Mic A", "Mic B"],
        "shutdown_pc": rec("shutdown_pc"),   # supplied by app but NOT whitelisted
    }
    ui = SettingsUI(store, history, lambda: dict(status), actions)
    launches: list[str] = []
    monkeypatch.setattr(ui, "_launch", lambda page: launches.append(page))
    monkeypatch.setattr(ui_server, "_focus_window", lambda title: False)
    ui.start()
    yield {"ui": ui, "store": store, "history": history, "status": status, "calls": calls, "launches": launches}
    ui.close()


def request(ui: SettingsUI, method: str, path: str, body=None, *, token: str | None | bool = True,
            host: str | None = None, ctype: str | None = "application/json", headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", ui.port, timeout=5)
    hdrs = {"Host": host or f"127.0.0.1:{ui.port}"}
    if token is True:
        hdrs["X-Speakkkk-Token"] = ui.token
    elif isinstance(token, str):
        hdrs["X-Speakkkk-Token"] = token
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        if ctype:
            hdrs["Content-Type"] = ctype
    hdrs.update(headers or {})
    conn.request(method, path, body=data, headers=hdrs)
    res = conn.getresponse()
    raw = res.read()
    conn.close()
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = raw
    return res.status, {k.lower(): v for k, v in res.getheaders()}, parsed


# ── auth & transport security ────────────────────────────────────────────────

def test_token_required(env):
    ui = env["ui"]
    assert request(ui, "GET", "/api/state", token=None)[0] == 401
    assert request(ui, "GET", "/api/state", token="nope")[0] == 403
    assert request(ui, "POST", "/api/config", {"changes": {"sounds": False}}, token=None)[0] == 401
    assert env["store"].cfg.sounds is True
    assert request(ui, "GET", "/api/state")[0] == 200


def test_token_is_random_per_instance(env):
    other = SettingsUI(env["store"], env["history"], lambda: {}, {})
    assert other.token != env["ui"].token and len(other.token) >= 24


def test_bad_host_rejected(env):
    ui = env["ui"]
    assert request(ui, "GET", "/api/state", host="evil.example.com")[0] == 403
    assert request(ui, "GET", "/api/state", host=f"evil.example.com:{ui.port}")[0] == 403
    assert request(ui, "GET", "/", host="attacker.test")[0] == 403
    assert request(ui, "GET", "/api/state", host="127.0.0.1:1")[0] == 403
    assert request(ui, "GET", "/api/state", host=f"localhost:{ui.port}")[0] == 200


def test_foreign_origin_rejected_and_no_cors(env):
    ui = env["ui"]
    status, headers, _ = request(ui, "GET", "/api/state", headers={"Origin": "https://evil.example.com"})
    assert status == 403
    status, headers, _ = request(ui, "GET", "/api/state", headers={"Origin": f"http://127.0.0.1:{ui.port}"})
    assert status == 200
    assert not any(k.startswith("access-control-") for k in headers)
    assert request(ui, "OPTIONS", "/api/config")[0] == 405


def test_post_requires_json(env):
    ui = env["ui"]
    body = json.dumps({"changes": {"sounds": False}}).encode()
    assert request(ui, "POST", "/api/config", body, ctype="text/plain")[0] == 415
    assert request(ui, "POST", "/api/config", body, ctype="application/x-www-form-urlencoded")[0] == 415
    assert request(ui, "POST", "/api/config", b"{not json")[0] == 400
    assert request(ui, "POST", "/api/config", [1, 2])[0] == 400
    assert env["store"].cfg.sounds is True
    assert request(ui, "GET", "/api/config")[0] == 405


# ── static files ─────────────────────────────────────────────────────────────

def test_index_has_csp_and_security_headers(env):
    status, headers, body = request(env["ui"], "GET", "/", token=None)
    assert status == 200
    assert headers["content-type"].startswith("text/html")
    csp = headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert headers["x-content-type-options"] == "nosniff"
    assert b"<title>speakkkk</title>" in body


def test_static_assets_served(env):
    ui = env["ui"]
    status, headers, _ = request(ui, "GET", "/app.js", token=None)
    assert status == 200 and headers["content-type"].startswith("text/javascript")
    status, headers, _ = request(ui, "GET", "/app.css?v=1", token=None)
    assert status == 200 and headers["content-type"].startswith("text/css")


@pytest.mark.parametrize("path", [
    "/../server.py",
    "/%2e%2e/server.py",
    "/..%2fserver.py",
    "/..%5cserver.py",
    "/%2e%2e%2f%2e%2e%2fconfig.py",
    "/web/../../config.py",
    "/C:/Windows/win.ini",
    "/.hidden",
    "/index.html%00.js",
    "/nope.txt",
    "/__init__.py",
])
def test_static_path_traversal_blocked(env, path):
    status, _, body = request(env["ui"], "GET", path, token=None)
    assert status == 404
    assert b"import" not in (body if isinstance(body, bytes) else json.dumps(body).encode())


# ── API ──────────────────────────────────────────────────────────────────────

def test_state_shape(env):
    status, _, data = request(env["ui"], "GET", "/api/state")
    assert status == 200
    assert set(data) >= {"config", "status", "models", "choices", "input_devices", "version"}
    assert data["config"]["hotkey"] == "ctrl+alt+space"
    assert data["status"]["state"] == "idle" and data["status"]["model"] == "tiny.en"
    assert any(m["id"] == "tiny.en" for m in data["models"])
    assert set(data["choices"]) >= {"modes", "devices", "inject_methods", "overlay_positions", "themes"}
    assert data["choices"]["themes"] == ["dark", "light", "system"]
    assert data["input_devices"] == ["Mic A", "Mic B"]
    assert data["version"] == "9.9.9"
    assert "shutdown_pc" not in data["actions"] and "toggle" in data["actions"]


def test_config_update(env):
    ui, store = env["ui"], env["store"]
    seen = []
    store.subscribe(lambda cfg, changed: seen.append(changed))
    status, _, data = request(ui, "POST", "/api/config", {"changes": {
        "sounds": False, "mode": "hold", "hotkey": "Ctrl+Shift+D", "vocabulary": ["CUDA", " cuda ", "Priya"],
        "replacements": {"gee pee tee": "GPT"}, "input_device": "Mic B", "max_record_seconds": 120.0,
    }})
    assert status == 200
    cfg = store.cfg
    assert cfg.sounds is False and cfg.mode == "hold" and cfg.hotkey == "ctrl+shift+d"
    assert cfg.vocabulary == ["CUDA", "Priya"]
    assert cfg.replacements == {"gee pee tee": "GPT"}
    assert cfg.input_device == "Mic B" and cfg.max_record_seconds == 120
    assert data["config"]["mode"] == "hold"
    assert "sounds" in data["changed"]
    assert seen and "mode" in seen[0]
    # persisted
    assert json.loads((Path(store._path)).read_text())["mode"] == "hold"


@pytest.mark.parametrize("changes", [
    {"nonexistent_key": 1},
    {"mode": "sometimes"},
    {"theme": "neon"},
    {"sounds": "yes"},
    {"max_record_seconds": "60"},
    {"max_record_seconds": 99999},
    {"history_size": True},
    {"vocabulary": "not a list"},
    {"vocabulary": [1, 2]},
    {"replacements": ["a", "b"]},
    {"hotkey": ""},
    {"hotkey": "ctrl++"},
    {"hotkey": "ctrl+esc"},
    {"input_device": 5},
    {},
])
def test_config_validation_errors(env, changes):
    before = env["store"].cfg.to_dict()
    status, _, data = request(env["ui"], "POST", "/api/config", {"changes": changes})
    assert status == 400
    assert isinstance(data.get("error"), str) and data["error"]
    assert env["store"].cfg.to_dict() == before


def test_config_missing_changes_is_400(env):
    assert request(env["ui"], "POST", "/api/config", {})[0] == 400


def test_history_list_and_search(env):
    ui = env["ui"]
    status, _, data = request(ui, "GET", "/api/history")
    assert status == 200
    assert [e["id"] for e in data["items"]] == ["c", "b", "a"]
    assert data["total"] == 3 and data["stats"]["count"] == 3
    _, _, data = request(ui, "GET", "/api/history?q=auth")
    assert [e["id"] for e in data["items"]] == ["c", "a"]  # case-insensitive
    _, _, data = request(ui, "GET", "/api/history?limit=1")
    assert len(data["items"]) == 1 and data["total"] == 3
    _, _, data = request(ui, "GET", "/api/history?q=zzz")
    assert data["items"] == [] and data["total"] == 0
    assert request(ui, "GET", "/api/history?limit=abc")[0] == 200


def test_history_delete_and_clear(env):
    ui, history = env["ui"], env["history"]
    status, _, data = request(ui, "POST", "/api/history/delete", {"id": "b"})
    assert status == 200 and data["stats"]["count"] == 2
    assert [e["id"] for e in history.items()] == ["c", "a"]
    assert request(ui, "POST", "/api/history/delete", {})[0] == 400
    assert request(ui, "POST", "/api/history/delete", {"id": 3})[0] == 400
    status, _, data = request(ui, "POST", "/api/history/clear", {})
    assert status == 200 and data["stats"]["count"] == 0
    assert history.items() == []


def test_action_whitelist(env):
    ui, calls = env["ui"], env["calls"]
    status, _, data = request(ui, "POST", "/api/action", {"name": "copy_text", "args": ["hi there"]})
    assert status == 200 and data["result"] == "copy_text-ok"
    assert calls == [("copy_text", ("hi there",))]
    status, _, data = request(ui, "POST", "/api/action", {"name": "toggle"})
    assert status == 200 and calls[-1] == ("toggle", ())
    # supplied by the app but not whitelisted
    assert request(ui, "POST", "/api/action", {"name": "shutdown_pc"})[0] == 403
    assert request(ui, "POST", "/api/action", {"name": "__class__"})[0] == 403
    assert request(ui, "POST", "/api/action", {"name": None})[0] == 403
    assert all(c[0] != "shutdown_pc" for c in calls)
    # whitelisted but not supplied
    assert request(ui, "POST", "/api/action", {"name": "reload_model"})[0] == 404
    assert request(ui, "POST", "/api/action", {"name": "toggle", "args": "x"})[0] == 400
    _, _, data = request(ui, "POST", "/api/action", {"name": "list_input_devices"})
    assert data["result"] == ["Mic A", "Mic B"]


def test_action_failure_is_500_with_message(env):
    ui = env["ui"]
    ui.actions["test_sound"] = lambda: (_ for _ in ()).throw(RuntimeError("no audio device"))
    status, _, data = request(ui, "POST", "/api/action", {"name": "test_sound"})
    assert status == 500 and "no audio device" in data["error"]


def test_status_errors_do_not_break_state(env):
    ui = env["ui"]
    ui.get_status = lambda: 1 / 0
    status, _, data = request(ui, "GET", "/api/state")
    assert status == 200 and data["status"]["state"] == "error"


# ── live events, open/close ──────────────────────────────────────────────────

class SSEClient:
    def __init__(self, ui: SettingsUI) -> None:
        self.conn = http.client.HTTPConnection("127.0.0.1", ui.port, timeout=5)
        self.conn.request("GET", "/api/events", headers={"Host": f"127.0.0.1:{ui.port}", "X-Speakkkk-Token": ui.token})
        self.res = self.conn.getresponse()
        assert self.res.status == 200
        assert self.res.getheader("Content-Type").startswith("text/event-stream")

    def next_event(self, want: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        event, data = None, []
        while time.monotonic() < deadline:
            line = self.res.fp.readline().decode().rstrip("\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
            elif line == "":
                if event == want and data:
                    return json.loads("".join(data))
                event, data = None, []
        raise AssertionError(f"no {want!r} event")

    def close(self) -> None:
        self.res.close()
        self.conn.close()


def wait_for(cond, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_events_require_token(env):
    assert request(env["ui"], "GET", "/api/events", token=None)[0] == 401


def test_events_stream(env):
    ui, store, status, history = env["ui"], env["store"], env["status"], env["history"]
    sse = SSEClient(ui)
    try:
        hello = sse.next_event("hello")
        assert hello["status"]["state"] == "idle"
        assert wait_for(lambda: ui.window_connected)
        time.sleep(0.5)  # let the watcher take its baseline
        store.update(theme="light")
        assert sse.next_event("config")["config"]["theme"] == "light"
        status["state"] = "recording"
        assert sse.next_event("status")["state"] == "recording"
        history.add("fresh words", duration_s=1.0, latency_s=0.2, model="tiny.en")
        assert sse.next_event("history")["last_id"] == history.last()["id"]
    finally:
        sse.close()


def test_open_launches_when_no_window(env):
    ui = env["ui"]
    ui.open("history")
    assert wait_for(lambda: env["launches"] == ["history"])
    ui.open("bogus")
    assert wait_for(lambda: env["launches"][-1:] == ["general"])


def test_open_navigates_connected_window(env):
    ui = env["ui"]
    sse = SSEClient(ui)
    try:
        sse.next_event("hello")
        assert wait_for(lambda: ui.window_connected)
        ui.open("about")
        nav = sse.next_event("navigate")
        assert nav["page"] == "about"
        assert request(ui, "POST", "/api/ack", {"nonce": nav["nonce"]})[0] == 200
        time.sleep(0.2)
        assert env["launches"] == []
    finally:
        sse.close()


def test_open_relaunches_when_window_does_not_ack(env, monkeypatch):
    ui = env["ui"]
    sse = SSEClient(ui)
    try:
        sse.next_event("hello")
        assert wait_for(lambda: ui.window_connected)
        ui.open("settings")
        assert sse.next_event("navigate")["page"] == "general"
        assert wait_for(lambda: env["launches"] == ["general"], timeout=4)
    finally:
        sse.close()


def test_close_stops_server_and_open_restarts(env):
    ui = env["ui"]
    sse = SSEClient(ui)
    sse.next_event("hello")
    old_port = ui.port
    closer = threading.Thread(target=ui.close)
    closer.start()
    assert sse.next_event("close") == {}
    sse.close()
    closer.join(5)
    assert not ui.is_running
    with pytest.raises(OSError):
        http.client.HTTPConnection("127.0.0.1", old_port, timeout=1).request("GET", "/")
    ui.close()  # idempotent
    ui.open("text")
    assert ui.is_running and ui.port
    assert wait_for(lambda: env["launches"] == ["text"])
    assert request(ui, "GET", "/api/state")[0] == 200


def test_url_and_browser_args(env, tmp_path):
    ui = env["ui"]
    url = ui.url("history")
    assert url == f"http://127.0.0.1:{ui.port}/?t={ui.token}#history"
    args = ui_server.browser_args("msedge.exe", url, tmp_path / "edge-profile")
    assert args[0] == "msedge.exe"
    assert f"--app={url}" in args
    assert f"--user-data-dir={tmp_path / 'edge-profile'}" in args
    assert "--window-size=980,700" in args and "--no-first-run" in args


def test_normalize_page():
    assert ui_server.normalize_page("settings") == "general"
    assert ui_server.normalize_page("History") == "history"
    assert ui_server.normalize_page("#about") == "about"
    assert ui_server.normalize_page("../../etc") == "general"
    assert ui_server.normalize_page(None) == "general"


def test_validate_changes_normalises():
    out = ui_server.validate_changes({
        "hotkey": " CTRL + Alt + Space ", "vocabulary": ["  a  b ", "A B", ""], "replacements": {" x ": "y", "": "z"},
        "input_device": "", "cpu_threads": 4.0,
    })
    assert out == {"hotkey": "ctrl+alt+space", "vocabulary": ["a b"], "replacements": {"x": "y"},
                   "input_device": None, "cpu_threads": 4}


def test_closed_window_is_detected_quickly(env):
    ui = env["ui"]
    sse = SSEClient(ui)
    sse.next_event("hello")
    assert wait_for(lambda: ui.window_connected)
    sse.close()
    assert wait_for(lambda: not ui.window_connected, timeout=2.0)
