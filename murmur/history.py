"""Transcript history stored as JSON Lines.

Each line holds one entry::

    {"id": "3f9c0a1b2c4d", "ts": "2026-12-16T20:41:07+05:00", "text": "...",
     "words": 12, "duration_s": 4.2, "latency_s": 0.61, "model": "tiny.en"}

Adding an entry appends one line. The file is rewritten atomically (temp file
then ``os.replace``) only on ``delete()``, on ``clear()``, and when it grows
past ``max_items * 1.2`` lines. Unreadable lines are skipped on load and
dropped at the next rewrite.

``max_items = 0`` turns history off: nothing is read from or written to disk,
and only the latest entry is kept in memory, so "paste last" still works.

History is a convenience, so a disk error is logged and never raised.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

__all__ = ["History"]

_COMPACT_FACTOR = 1.2


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _local_date(ts: str) -> date | None:
    try:
        dt = datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone()  # convert to local time before taking the date
    return dt.date()


def _num(value: Any) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    return f if f == f and f not in (float("inf"), float("-inf")) else 0.0


def _normalize(raw: Any) -> dict | None:
    """Return a clean entry, or None if *raw* isn't a usable history record."""
    if not isinstance(raw, dict):
        return None
    text = raw.get("text")
    entry_id = raw.get("id")
    if not isinstance(text, str) or not isinstance(entry_id, str) or not entry_id:
        return None
    words = raw.get("words")
    if not isinstance(words, int) or isinstance(words, bool) or words < 0:
        words = len(text.split())
    return {
        "id": entry_id,
        "ts": raw.get("ts") if isinstance(raw.get("ts"), str) else "",
        "text": text,
        "words": words,
        "duration_s": _num(raw.get("duration_s")),
        "latency_s": _num(raw.get("latency_s")),
        "model": raw.get("model") if isinstance(raw.get("model"), str) else "",
    }


class History:
    """Thread-safe, append-mostly transcript history."""

    def __init__(self, path: Path, max_items: int = 500) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._max = max(0, int(max_items))
        self._items: list[dict] = []        # oldest first
        self._file_lines = 0                 # non-empty lines currently in the file
        self._needs_newline = False          # file ends without "\n" (torn write)
        if self._max:
            self._load()

    # -- max_items ------------------------------------------------------------

    @property
    def max_items(self) -> int:
        return self._max

    @max_items.setter
    def max_items(self, value: int) -> None:
        value = max(0, int(value))
        with self._lock:
            old, self._max = self._max, value
            if value == 0:
                self._items = self._items[-1:]
                return
            if old == 0:
                # Turning history back on: start from what's on disk, then add this session's entry.
                session = self._items
                self._load()
                known = {e["id"] for e in self._items}
                for e in session:
                    if e["id"] not in known:
                        self._items.append(e)
                        self._append_line(e)
            if len(self._items) > value:
                self._items = self._items[-value:]
            if self._file_lines > len(self._items):
                self._rewrite()

    # -- public API -----------------------------------------------------------

    def add(self, text: str, *, duration_s: float, latency_s: float, model: str) -> dict:
        entry = {
            "id": uuid.uuid4().hex[:12],
            "ts": _now_iso(),
            "text": text,
            "words": len(text.split()),
            "duration_s": round(_num(duration_s), 3),
            "latency_s": round(_num(latency_s), 3),
            "model": str(model or ""),
        }
        with self._lock:
            if self._max == 0:
                self._items = [entry]
                return dict(entry)
            self._items.append(entry)
            if len(self._items) > self._max:
                del self._items[: len(self._items) - self._max]
            if self._file_lines + 1 > self._compact_threshold():
                self._rewrite()
            else:
                self._append_line(entry)
        return dict(entry)

    def items(self, limit: int | None = None) -> list[dict]:
        """Entries, newest first (copies, safe to mutate)."""
        with self._lock:
            seq = self._items[::-1]
            if limit is not None:
                seq = seq[: max(0, int(limit))]
            return [dict(e) for e in seq]

    def last(self) -> dict | None:
        with self._lock:
            return dict(self._items[-1]) if self._items else None

    def get(self, entry_id: str) -> dict | None:
        with self._lock:
            for e in self._items:
                if e["id"] == entry_id:
                    return dict(e)
        return None

    def delete(self, entry_id: str) -> None:
        with self._lock:
            before = len(self._items)
            self._items = [e for e in self._items if e["id"] != entry_id]
            if len(self._items) != before and self._max:
                self._rewrite()

    def clear(self) -> None:
        with self._lock:
            self._items = []
            if self._max:
                self._rewrite()

    def stats(self) -> dict:
        with self._lock:
            items = list(self._items)
        today = date.today()
        count = len(items)
        words = sum(e["words"] for e in items)
        audio = sum(e["duration_s"] for e in items)
        latency = sum(e["latency_s"] for e in items)
        words_today = sum(e["words"] for e in items if _local_date(e["ts"]) == today)
        return {
            "count": count,
            "words": words,
            "audio_seconds": round(audio, 2),
            "avg_latency_s": round(latency / count, 3) if count else 0.0,
            "words_today": words_today,
        }

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    # -- persistence ----------------------------------------------------------

    def _compact_threshold(self) -> int:
        return max(int(self._max * _COMPACT_FACTOR), self._max + 1)

    def _load(self) -> None:
        self._items = []
        self._file_lines = 0
        self._needs_newline = False
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return
        except OSError as exc:
            log.error("history: could not read %s (%s)", self.path, exc)
            return
        self._needs_newline = bool(raw) and not raw.endswith(b"\n")
        bad = 0
        seen: set[str] = set()
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            self._file_lines += 1
            try:
                entry = _normalize(json.loads(line))
            except ValueError:
                entry = None
            if entry is None or entry["id"] in seen:
                bad += 1
                continue
            seen.add(entry["id"])
            self._items.append(entry)
        if bad:
            log.warning("history: skipped %d unreadable line(s) in %s", bad, self.path)
        if len(self._items) > self._max:
            self._items = self._items[-self._max:]
        if self._file_lines > self._compact_threshold():
            self._rewrite()

    def _append_line(self, entry: dict) -> None:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        if self._needs_newline:
            line = "\n" + line
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
                fh.flush()
            self._needs_newline = False
            self._file_lines += 1
        except OSError as exc:
            log.error("history: could not append to %s (%s)", self.path, exc)

    def _rewrite(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        data = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self._items)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    # On Windows, antivirus or a file indexer can briefly hold the file open.
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
            self._file_lines = len(self._items)
            self._needs_newline = False
        except OSError as exc:
            log.error("history: could not rewrite %s (%s)", self.path, exc)
            try:
                tmp.unlink()
            except OSError:
                pass
