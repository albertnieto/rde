"""Progress reporting for long computations.

``ProgressCallback`` is ``callback(done, total, detail)``. Tools that may run
for a long time accept one as ``on_progress``. ``StageHeartbeat`` keeps
reporting while a single long step runs; ``throttled_progress`` limits how
often a callback fires.
"""

from __future__ import annotations

import threading
import time
from typing import Callable


ProgressCallback = Callable[[int, int, str], None]


class StageHeartbeat:
    """Emit a live pulse while a non-iterative stage is running."""

    def __init__(
        self,
        callback: ProgressCallback | None,
        *,
        label: str,
        total: int = 0,
        interval_s: float = 5.0,
    ) -> None:
        self._callback = callback
        self._label = label
        self._total = total
        self._interval = interval_s
        self._stop = threading.Event()
        self._started = time.monotonic()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the daemon pulse thread and report the stage immediately."""
        if self._callback is None:
            return
        self._callback(0, self._total, f"{self._label}: started")
        self._thread = threading.Thread(
            target=self._loop,
            name="rde-stage-heartbeat",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, detail: str | None = None) -> None:
        """Stop the pulse thread and optionally report completion."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._callback is not None and detail is not None:
            self._callback(self._total, self._total, f"{self._label}: {detail}")

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            elapsed = format_duration(time.monotonic() - self._started)
            if self._callback is not None:
                self._callback(
                    0,
                    self._total,
                    f"{self._label}: still running ({elapsed} elapsed)",
                )


def throttled_progress(
    callback: ProgressCallback | None,
    *,
    min_interval_s: float = 1.0,
    every_n: int | None = None,
) -> ProgressCallback | None:
    """Throttle count callbacks by count or elapsed wall-clock time."""
    if callback is None:
        return None
    if min_interval_s < 0:
        raise ValueError("min_interval_s must be non-negative")
    if every_n is not None and every_n < 1:
        raise ValueError("every_n must be positive when provided")

    lock = threading.Lock()
    last_done = -1
    last_emit = 0.0

    def _wrapped(done: int, total: int, detail: str) -> None:
        nonlocal last_done, last_emit
        now = time.monotonic()
        with lock:
            terminal = total > 0 and done >= total
            first = last_done < 0
            count_due = every_n is not None and done - last_done >= every_n
            time_due = now - last_emit >= min_interval_s
            if not (first or terminal or count_due or time_due):
                return
            last_done = done
            last_emit = now
        callback(done, total, detail)

    return _wrapped


def format_duration(seconds: float) -> str:
    """Short human duration, for example ``"42s"``, ``"3m 05s"``, ``"1h 02m"``."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"
