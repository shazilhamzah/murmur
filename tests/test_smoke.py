from __future__ import annotations

from murmur import __version__
from murmur.__main__ import main


def test_smoke_test_writes_ok(tmp_path):
    out = tmp_path / "s.txt"
    rc = main(["--smoke-test", str(out)])
    assert rc == 0
    assert out.read_text(encoding="utf-8").startswith(f"ok murmur {__version__}")
