"""Live captions: re-transcribe the recording continuously while the user speaks.

Whisper isn't a streaming model, so the loop re-reads the audio captured so far,
back to back, as fast as the engine allows (about every 0.2 s for tiny.en on a
laptop CPU, faster on a GPU), and reports the text it hears. Earlier words may
be revised as more context arrives; the overlay fades changes in.

Long dictations stay cheap: once the not-yet-confirmed window grows past
``COMMIT_AFTER_S``, every finished segment except the last is locked in and the
window restarts after it, so each pass reads at most ~20 s of audio.

The caption is a preview only: the text that gets pasted still comes from one
full transcription of the whole recording when the user stops.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
COMMIT_AFTER_S = 20.0     # lock in finished segments once the open window is this long
MIN_NEW_AUDIO_S = 0.06    # don't re-run until at least this much new audio arrived
PROMPT_TAIL_CHARS = 160   # committed text fed back as context for the next window

Snapshot = Callable[[float], "tuple[np.ndarray, float]"]


class LiveCaptioner:
    """Runs on its own thread from :meth:`start` until :meth:`stop`."""

    def __init__(
        self,
        get_transcriber: Callable[[], Any],
        snapshot: Snapshot,
        on_caption: Callable[[str], None],
        *,
        base_prompt: str | None = None,
        process: Callable[[str], str] | None = None,
    ) -> None:
        self._get_transcriber = get_transcriber
        self._snapshot = snapshot
        self._on_caption = on_caption
        self._base_prompt = base_prompt
        self._process = process
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.passes = 0                      # for tests / diagnostics
        self.pass_times: list[float] = []

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="speakkkk-live", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 0.0) -> None:
        """Stop the loop; no caption is reported after this returns."""
        self._stop.set()
        thread = self._thread
        if thread is not None and timeout > 0 and thread is not threading.current_thread():
            thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- loop -----------------------------------------------------------------

    def _prompt(self, committed: list[str]) -> str | None:
        tail = " ".join(committed)[-PROMPT_TAIL_CHARS:].strip()
        parts = [p for p in (self._base_prompt, tail) if p]
        return " ".join(parts) or None

    def _emit(self, text: str) -> None:
        if self._stop.is_set():
            return
        try:
            self._on_caption(text)
        except Exception:
            log.debug("live caption callback failed", exc_info=True)

    def _loop(self) -> None:
        committed: list[str] = []
        commit_s = 0.0
        last_end = -1.0
        last_text = ""
        errors = 0
        while not self._stop.is_set():
            transcriber = self._get_transcriber()
            if transcriber is None:            # model still loading: wait for it
                self._stop.wait(0.1)
                continue
            try:
                audio, start_s = self._snapshot(commit_s)
            except Exception:
                log.debug("live snapshot failed", exc_info=True)
                self._stop.wait(0.1)
                continue
            end_s = start_s + audio.size / SAMPLE_RATE
            if end_s - last_end < MIN_NEW_AUDIO_S:
                self._stop.wait(0.02)
                continue
            last_end = end_s
            window = audio.size / SAMPLE_RATE

            t0 = time.perf_counter()
            try:
                if window > COMMIT_AFTER_S:
                    segs = transcriber.transcribe_live(audio, self._prompt(committed), timestamps=True)
                    if len(segs) >= 2:
                        keep = segs[:-1]
                        committed.extend(t for _s, _e, t in keep)
                        commit_s = start_s + keep[-1][1]
                        tail = segs[-1][2]
                    else:                         # one long run-on segment: lock it all
                        committed.extend(t for _s, _e, t in segs)
                        commit_s = end_s
                        tail = ""
                else:
                    segs = transcriber.transcribe_live(audio, self._prompt(committed))
                    tail = " ".join(t for _s, _e, t in segs)
                errors = 0
            except Exception:
                errors += 1
                if errors == 1:
                    log.warning("live caption pass failed", exc_info=True)
                self._stop.wait(min(1.0, 0.2 * errors))
                continue
            self.passes += 1
            if segs:  # silent stretches are skipped without decoding; don't count them
                self.pass_times.append(time.perf_counter() - t0)

            text = " ".join(p for p in (*committed, tail) if p).strip()
            if self._process is not None and text:
                try:
                    text = self._process(text).strip()
                except Exception:
                    log.debug("live caption post-processing failed", exc_info=True)
            if text != last_text:
                last_text = text
                self._emit(text)
