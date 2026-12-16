"""Live captions from your real microphone, printed in the terminal.

    python scripts/live_mic_demo.py [--seconds 20] [--model tiny.en]

Speak after the countdown. The caption line updates as you talk (that's what
the overlay shows); when time's up, the final full transcription (what would be
pasted) is printed with timing stats.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from speakkkk import postprocess  # noqa: E402
from speakkkk.config import Config, ConfigStore  # noqa: E402
from speakkkk.live import LiveCaptioner  # noqa: E402
from speakkkk.recorder import AudioRecorder  # noqa: E402
from speakkkk.transcriber import Transcriber  # noqa: E402

DIM, BOLD, RESET, CLEAR = "\033[2m", "\033[1m", "\033[0m", "\033[2K\r"


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    os.system("")  # enable ANSI escapes in classic consoles
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--model", default=None, help="defaults to the model in your settings")
    args = ap.parse_args()

    user_cfg = ConfigStore.load(apply_env=False).cfg
    model = args.model or user_cfg.model
    cfg = Config.from_dict({**user_cfg.to_dict(), "trailing_space": False})

    print(f"Loading {model}…", flush=True)
    t = Transcriber(model, device=cfg.device, compute_type=cfg.compute_type, language=cfg.language,
                    cpu_threads=cfg.cpu_threads)
    t.warmup()
    print(f"{model} on {t.device} ({t.compute_type})  ·  mic: {cfg.input_device or 'Windows default'}")

    width = max(40, shutil.get_terminal_size((100, 20)).columns - 12)
    lock = threading.Lock()
    state = {"text": "", "updates": 0, "t0": 0.0}

    def show(text: str) -> None:
        with lock:
            state["text"] = text
            state["updates"] += 1
            line = text.replace("\n", " ⏎ ")
            if len(line) > width:
                line = "…" + line[-(width - 1):]
            elapsed = time.monotonic() - state["t0"]
            sys.stdout.write(f"{CLEAR}{DIM}{elapsed:5.1f}s{RESET}  {line}")
            sys.stdout.flush()

    rec = AudioRecorder(device=cfg.input_device, max_seconds=args.seconds + 5)
    for n in (3, 2, 1):
        sys.stdout.write(f"{CLEAR}{BOLD}Speak in {n}…{RESET}")
        sys.stdout.flush()
        time.sleep(0.7)
    sys.stdout.write(f"{CLEAR}{BOLD}Recording — talk now ({args.seconds:.0f}s){RESET}\n")
    sys.stdout.flush()

    rec.start()
    state["t0"] = time.monotonic()
    live = LiveCaptioner(lambda: t, rec.snapshot, show,
                         base_prompt=postprocess.build_initial_prompt(cfg),
                         process=lambda x: postprocess.process(x, cfg))
    live.start()
    time.sleep(args.seconds)
    live.stop(timeout=2)
    audio = rec.stop()

    t0 = time.perf_counter()
    final = postprocess.process(t.transcribe(audio, initial_prompt=postprocess.build_initial_prompt(cfg)), cfg)
    final_ms = (time.perf_counter() - t0) * 1000
    pt = sorted(live.pass_times) or [0.0]
    print("\n")
    print(f"{BOLD}Final text (what gets pasted):{RESET}\n{final or '(no speech detected)'}\n")
    n = len(live.pass_times)
    print(f"live updates while speaking: {n} · each took {pt[len(pt) // 2] * 1000:.0f} ms (median), "
          f"so captions refresh about {1 / max(pt[len(pt) // 2], 1e-3):.0f}×/s · final pass {final_ms:.0f} ms")


if __name__ == "__main__":
    main()
