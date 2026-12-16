"""Preview the speakkkk settings & history window with fake data.

    python scripts/preview_ui.py               # serve until Ctrl+C, print the URL
    python scripts/preview_ui.py --open        # also open the real Edge app window
    python scripts/preview_ui.py --seconds 60  # auto-exit after 60 s
    python scripts/preview_ui.py --cycle       # cycle the status (recording → transcribing → idle)
    python scripts/preview_ui.py --empty       # start with no history

Uses a temporary SPEAKKKK_HOME so your real config is never touched.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_tmp = tempfile.mkdtemp(prefix="speakkkk-preview-")
os.environ["SPEAKKKK_HOME"] = _tmp

from speakkkk.config import ConfigStore, config_path  # noqa: E402
from speakkkk.ui import SettingsUI  # noqa: E402

SAMPLES = [
    (0.02, "Can you refactor the auth middleware so the token check happens before we hit the database?"),
    (0.3, "Let's push the design review to Thursday afternoon, and loop in Priya from the platform team."),
    (1.2, "Write a unit test that covers the empty input case and the corrupted line case for the history file."),
    (3.5, "Okay, new idea: the overlay should fade in from the bottom edge and never steal focus."),
    (5.0, "Remind me to rename the config keys before the release. Also double check the CUDA fallback path."),
    (26, "Thanks for the quick turnaround on this. The new build feels noticeably faster on my laptop."),
    (28, "Summarize the meeting notes in three bullet points and send them to the channel."),
    (49, "git commit dash m fix clipboard restore when the user copies something mid dictation"),
    (52, "The latency numbers look good: about six hundred milliseconds end to end on the small model with a GPU, "
         "which is fast enough that it feels instant when you're dictating into a chat box or a terminal."),
    (75, "Draft a polite reply saying we can't support Windows 7, but Windows 10 and 11 both work great."),
]


class FakeHistory:
    """In-memory stand-in for speakkkk.history.History (same interface)."""

    def __init__(self, entries: list[dict] | None = None, max_items: int = 500) -> None:
        self._items: list[dict] = list(entries or [])  # newest first
        self._lock = threading.Lock()
        self.max_items = max_items

    def add(self, text: str, *, duration_s: float, latency_s: float, model: str,
            ts: datetime | None = None) -> dict:
        entry = {
            "id": uuid.uuid4().hex[:12],
            "ts": (ts or datetime.now()).isoformat(timespec="seconds"),
            "text": text,
            "words": len(text.split()),
            "duration_s": round(duration_s, 2),
            "latency_s": round(latency_s, 2),
            "model": model,
        }
        with self._lock:
            self._items.insert(0, entry)
            del self._items[self.max_items:]
        return entry

    def items(self, limit: int | None = None) -> list[dict]:
        with self._lock:
            return [dict(e) for e in (self._items if limit is None else self._items[:limit])]

    def last(self) -> dict | None:
        with self._lock:
            return dict(self._items[0]) if self._items else None

    def delete(self, entry_id: str) -> None:
        with self._lock:
            self._items = [e for e in self._items if e["id"] != entry_id]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stats(self) -> dict:
        with self._lock:
            items = list(self._items)
        today = datetime.now().date()
        n = len(items)
        return {
            "count": n,
            "words": sum(e["words"] for e in items),
            "audio_seconds": round(sum(e["duration_s"] for e in items), 1),
            "avg_latency_s": round(sum(e["latency_s"] for e in items) / n, 3) if n else 0.0,
            "words_today": sum(e["words"] for e in items if datetime.fromisoformat(e["ts"]).date() == today),
        }


def seeded_history() -> FakeHistory:
    hist = FakeHistory()
    now = datetime.now()
    for hours_ago, text in reversed(SAMPLES):
        words = len(text.split())
        hist.add(text, duration_s=words * 0.42 + 0.8, latency_s=0.35 + words * 0.012,
                 model="small.en" if hours_ago < 30 else "base.en", ts=now - timedelta(hours=hours_ago))
    return hist


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=0, help="auto-exit after N seconds (0 = run until Ctrl+C)")
    ap.add_argument("--open", action="store_true", help="open the real app window (Edge --app)")
    ap.add_argument("--page", default="settings")
    ap.add_argument("--cycle", action="store_true", help="cycle through status states")
    ap.add_argument("--empty", action="store_true", help="start with an empty history")
    ap.add_argument("--theme", choices=["dark", "light", "system"], default="dark")
    args = ap.parse_args()

    store = ConfigStore.load(config_path(), apply_env=False)
    store.update(model="small.en", vocabulary=["speakkkk", "Antigravity", "CUDA", "Priya", "faster-whisper"],
                 replacements={"gee pee tee": "GPT", "dot pie": ".py"}, theme=args.theme)
    history = FakeHistory() if args.empty else seeded_history()

    status = {"state": "idle", "model": "small.en", "device": "cuda", "compute_type": "float16",
              "model_loaded": True, "version": "2.0.0", "message": None}

    def get_status() -> dict:
        return dict(status, model=store.cfg.model)

    def log(name):
        def fn(*a):
            print(f"[action] {name}{a!r}", flush=True)
        return fn

    actions = {
        "toggle": log("toggle"),
        "reload_model": log("reload_model"),
        "copy_text": log("copy_text"),
        "paste_text": log("paste_text"),
        "open_config_folder": log("open_config_folder"),
        "test_sound": log("test_sound"),
        "list_input_devices": lambda: ["Microphone (Realtek(R) Audio)", "Headset Microphone (Jabra Evolve2 65)",
                                       "Studio Mic (Shure MV7)"],
    }

    ui = SettingsUI(store, history, get_status, actions)
    url = ui.url(args.page)
    print(f"speakkkk preview: {url}", flush=True)
    print(f"(SPEAKKKK_HOME={_tmp})", flush=True)
    if args.open:
        ui.open(args.page)

    stop_at = time.monotonic() + args.seconds if args.seconds else None
    cycle = ["recording", "transcribing", "idle", "idle"]
    i = 0
    try:
        while stop_at is None or time.monotonic() < stop_at:
            time.sleep(2.0)
            if args.cycle:
                status["state"] = cycle[i % len(cycle)]
                if status["state"] == "idle" and cycle[(i - 1) % len(cycle)] == "transcribing":
                    history.add("This entry arrived live while the window was open.",
                                duration_s=2.4, latency_s=0.41, model=store.cfg.model)
                i += 1
    except KeyboardInterrupt:
        pass
    finally:
        ui.close()
        shutil.rmtree(_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
