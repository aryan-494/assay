"""Graceful shutdown.

  1st SIGTERM/SIGINT  stop claiming new jobs; the current job keeps running (drain).
  grace period over   (SHUTDOWN_GRACE_SECONDS) or 2nd signal: ask the current job to stop at its next checkpoint;
                      it is released back to the queue without using up an attempt.
  SIGKILL / no checkpoint reached in time: nothing is released, the stale-job reaper recovers it later.

Docker sends SIGTERM and waits `stop_grace_period` (10s by default) before SIGKILL: set it a bit longer than
SHUTDOWN_GRACE_SECONDS in compose.
"""
from __future__ import annotations

import logging
import signal
import threading

from evalrag_ai.core.logging import kv

log = logging.getLogger(__name__)


class ShutdownState:
    def __init__(self, grace_seconds: float) -> None:
        self.grace = grace_seconds
        self.stop = threading.Event()      # do not claim more jobs
        self.release = threading.Event()   # stop the current job at its next checkpoint and give it back
        self._timer: threading.Timer | None = None

    def request(self, reason: str = "requested") -> None:
        if self.stop.is_set():
            if not self.release.is_set():
                log.warning("second shutdown request: releasing the current job at its next checkpoint")
            self.release.set()
            return
        log.info("shutdown requested; finishing the current job " + kv(reason=reason, grace_s=self.grace))
        self.stop.set()
        if self.grace <= 0:
            self.release.set()
        else:
            self._timer = threading.Timer(self.grace, self._grace_over)
            self._timer.daemon = True
            self._timer.start()

    def _grace_over(self) -> None:
        log.warning("shutdown grace period over: releasing the current job at its next checkpoint")
        self.release.set()

    def cancel_timer(self) -> None:
        if self._timer:
            self._timer.cancel()

    def install_signal_handlers(self) -> None:
        """Only valid in the main thread."""
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda signum, _frame: self.request(signal.Signals(signum).name))
