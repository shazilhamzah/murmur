import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from speakkkk.history import History


def add(h, text="hello world", **kw):
    params = {"duration_s": 1.5, "latency_s": 0.25, "model": "tiny.en"}
    params.update(kw)
    return h.add(text, **params)


def file_lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_add_returns_entry_with_contract_fields(tmp_path):
    h = History(tmp_path / "h.jsonl")
    e = add(h, "one two three")
    assert set(e) == {"id", "ts", "text", "words", "duration_s", "latency_s", "model"}
    assert len(e["id"]) == 12 and int(e["id"], 16) >= 0
    assert e["words"] == 3
    assert e["text"] == "one two three"
    assert e["model"] == "tiny.en"
    ts = datetime.fromisoformat(e["ts"])
    assert ts.tzinfo is not None  # local time with an offset
    assert abs((datetime.now().astimezone() - ts).total_seconds()) < 5


def test_persists_and_reloads_newest_first(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p)
    ids = [add(h, f"entry {i}")["id"] for i in range(5)]
    assert len(file_lines(p)) == 5
    h2 = History(p)
    assert [e["id"] for e in h2.items()] == ids[::-1]
    assert h2.last()["id"] == ids[-1]
    assert [e["id"] for e in h2.items(limit=2)] == ids[:-3:-1]
    assert h2.items(limit=0) == []


def test_items_are_copies(tmp_path):
    h = History(tmp_path / "h.jsonl")
    add(h, "abc")
    h.items()[0]["text"] = "mutated"
    h.last()["text"] = "mutated"
    assert h.last()["text"] == "abc"


def test_empty_history(tmp_path):
    h = History(tmp_path / "missing" / "h.jsonl")
    assert h.items() == []
    assert h.last() is None
    assert h.stats() == {"count": 0, "words": 0, "audio_seconds": 0, "avg_latency_s": 0.0, "words_today": 0}


def test_creates_parent_directory(tmp_path):
    p = tmp_path / "a" / "b" / "h.jsonl"
    h = History(p)
    add(h)
    assert p.exists()


def test_delete_and_clear(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p)
    a, b, c = (add(h, t) for t in ("a", "b", "c"))
    h.delete(b["id"])
    assert [e["id"] for e in h.items()] == [c["id"], a["id"]]
    assert [e["id"] for e in History(p).items()] == [c["id"], a["id"]]
    h.delete("nope")  # unknown id is a no-op
    assert len(h) == 2
    h.clear()
    assert h.items() == []
    assert History(p).items() == []
    add(h, "after clear")
    assert [e["text"] for e in History(p).items()] == ["after clear"]


def test_rotation_compacts_file(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p, max_items=10)
    for i in range(12):  # up to 12 lines (10 * 1.2) appends without rewriting
        add(h, f"t{i}")
    assert len(file_lines(p)) == 12
    assert len(h.items()) == 10
    add(h, "t12")  # 13th line would exceed the threshold, so the file is compacted
    assert len(file_lines(p)) == 10
    texts = [e["text"] for e in History(p, max_items=10).items()]
    assert texts == [f"t{i}" for i in range(12, 2, -1)]
    for i in range(13, 40):
        add(h, f"t{i}")
    assert len(file_lines(p)) <= 12
    assert [e["text"] for e in h.items()][0] == "t39"
    assert len(History(p, max_items=10).items()) == 10


def test_load_trims_and_compacts_oversized_file(tmp_path):
    p = tmp_path / "h.jsonl"
    big = History(p, max_items=100)
    for i in range(50):
        add(big, f"t{i}")
    small = History(p, max_items=5)
    assert [e["text"] for e in small.items()] == [f"t{i}" for i in range(49, 44, -1)]
    assert len(file_lines(p)) == 5


def test_shrinking_max_items_at_runtime(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p, max_items=20)
    for i in range(10):
        add(h, f"t{i}")
    h.max_items = 3
    assert h.max_items == 3
    assert [e["text"] for e in h.items()] == ["t9", "t8", "t7"]
    assert len(file_lines(p)) == 3


def test_corrupted_lines_are_skipped(tmp_path):
    p = tmp_path / "h.jsonl"
    good = {"id": "aaaaaaaaaaaa", "ts": "2026-01-01T10:00:00+00:00", "text": "good one",
            "words": 2, "duration_s": 1.0, "latency_s": 0.5, "model": "base.en"}
    lines = [
        json.dumps(good),
        "{not json",
        "",
        json.dumps([1, 2, 3]),
        json.dumps({"id": "bbbbbbbbbbbb"}),             # no text
        json.dumps({"text": "no id"}),
        "\x00\x01garbage",
        json.dumps({"id": "cccccccccccc", "text": "loose fields", "duration_s": "x", "words": "many"}),
        json.dumps(good),                               # duplicate id
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    h = History(p)
    texts = [e["text"] for e in h.items()]
    assert texts == ["loose fields", "good one"]
    loose = h.items()[0]
    assert loose["words"] == 2 and loose["duration_s"] == 0.0 and loose["model"] == ""
    add(h, "new")
    assert [e["text"] for e in History(p).items()] == ["new", "loose fields", "good one"]


def test_torn_last_line_does_not_corrupt_next_append(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p)
    add(h, "first")
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"id": "half', )  # simulated crash mid-write, no newline
    h2 = History(p)
    add(h2, "second")
    assert [e["text"] for e in History(p).items()] == ["second", "first"]


def test_invalid_utf8_tolerated(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p)
    add(h, "ok")
    with open(p, "ab") as fh:
        fh.write(b"\xff\xfe\xfa broken\n")
    assert [e["text"] for e in History(p).items()] == ["ok"]


def test_unicode_roundtrip(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p)
    add(h, "café naïve 😀 日本語")
    assert History(p).last()["text"] == "café naïve 😀 日本語"


def test_stats(tmp_path):
    p = tmp_path / "h.jsonl"
    yesterday = (datetime.now().astimezone() - timedelta(days=1, hours=1)).isoformat(timespec="seconds")
    old = {"id": "000000000001", "ts": yesterday, "text": "old words here", "words": 3,
           "duration_s": 10.0, "latency_s": 1.0, "model": "tiny.en"}
    p.write_text(json.dumps(old) + "\n", encoding="utf-8")
    h = History(p)
    add(h, "one two", duration_s=2.0, latency_s=0.5)
    add(h, "three four five", duration_s=3.0, latency_s=1.5)
    s = h.stats()
    assert s["count"] == 3
    assert s["words"] == 8
    assert s["audio_seconds"] == pytest.approx(15.0)
    assert s["avg_latency_s"] == pytest.approx(1.0)
    assert s["words_today"] == 5


def test_words_today_uses_local_date_for_other_offsets(tmp_path):
    p = tmp_path / "h.jsonl"
    # "now" stored in UTC must still count as today once converted to local time.
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    p.write_text(json.dumps({"id": "000000000002", "ts": now_utc, "text": "a b c d"}) + "\n", encoding="utf-8")
    assert History(p).stats()["words_today"] == 4


def test_max_items_zero_does_not_persist(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p, max_items=0)
    e1 = add(h, "first")
    e2 = add(h, "second")
    assert e1["id"] != e2["id"]
    assert not p.exists()
    assert h.last()["text"] == "second"
    assert len(h.items()) == 1
    h.clear()
    assert h.last() is None and not p.exists()


def test_max_items_zero_ignores_existing_file(tmp_path):
    p = tmp_path / "h.jsonl"
    add(History(p), "persisted")
    before = p.read_bytes()
    h = History(p, max_items=0)
    assert h.items() == []
    add(h, "private")
    assert p.read_bytes() == before


def test_reenabling_history(tmp_path):
    p = tmp_path / "h.jsonl"
    add(History(p), "persisted")
    h = History(p, max_items=0)
    add(h, "session")
    h.max_items = 50
    assert [e["text"] for e in h.items()] == ["session", "persisted"]
    assert [e["text"] for e in History(p).items()] == ["session", "persisted"]


def test_thread_safety(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p, max_items=1000)
    n_threads, per_thread = 16, 40
    errors = []
    barrier = threading.Barrier(n_threads)

    def worker(t):
        try:
            barrier.wait()
            for i in range(per_thread):
                add(h, f"thread {t} item {i}")
                h.items(limit=5)
                h.stats()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    total = n_threads * per_thread
    assert len(h) == total
    lines = file_lines(p)
    assert len(lines) == total
    for line in lines:
        json.loads(line)  # no interleaved writes
    reloaded = History(p, max_items=1000)
    assert len(reloaded.items()) == total
    assert len({e["id"] for e in reloaded.items()}) == total


def test_thread_safety_with_rotation_and_deletes(tmp_path):
    p = tmp_path / "h.jsonl"
    h = History(p, max_items=25)
    errors = []

    def adder():
        try:
            for i in range(100):
                add(h, f"x{i}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def deleter():
        try:
            for _ in range(100):
                last = h.last()
                if last:
                    h.delete(last["id"])
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=adder) for _ in range(6)] + [threading.Thread(target=deleter) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(h) <= 25
    reloaded = History(p, max_items=25)
    assert [e["id"] for e in reloaded.items()] == [e["id"] for e in h.items()]
