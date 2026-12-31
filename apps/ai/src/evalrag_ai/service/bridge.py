"""Bounded handoff between a synchronous run and an asynchronous HTTP request."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from evalrag_ai.service.auth import Claims
from evalrag_ai.service.events import VerifiedEventEncoder
from evalrag_ai.service.request import QueryRequest

log = logging.getLogger(__name__)

# No upstream exception text ever crosses the service boundary.
_START_FAILURES = {
    "recipe_not_found": 404,
    "request_conflict": 409,
    "invalid_request": 422,
    "service_unavailable": 503,
    "deadline_exceeded": 504,
    "internal_error": 500,
}


class StartFailure(Exception):
    def __init__(self, code: str):
        self.code = code if code in _START_FAILURES else "internal_error"
        super().__init__(self.code)

    @property
    def status(self):
        return _START_FAILURES[self.code]


class Busy(Exception):
    """No available capacity (or the service is draining)."""


class StreamEnded(Exception):
    """The producer exited without another frame."""


@dataclass(frozen=True, slots=True)
class PreparedRun:
    run_id: UUID
    events: Iterator


class RunFactory(Protocol):
    def __call__(
        self, claims: Claims, query: QueryRequest,
        cancel: threading.Event, deadline: float,
    ) -> AbstractContextManager[PreparedRun]: ...


@dataclass(frozen=True, slots=True)
class Frame:
    body: bytes
    terminal: bool = False


class QueryJob:
    """Exactly one producer thread owns the run and all its resources."""

    def __init__(
        self, factory: RunFactory, claims: Claims, query: QueryRequest,
        *, timeout: float, release,
    ):
        self.factory = factory
        self.claims = claims
        self.query = query
        self.deadline = time.monotonic() + timeout
        self.cancel = threading.Event()
        self.finished = threading.Event()
        self._release = release
        self._loop = asyncio.get_running_loop()
        self._changed = asyncio.Event()
        # One queued frame, plus at most one held by the producer.
        self._queue: queue.Queue[Frame | StartFailure] = queue.Queue(maxsize=1)
        self._thread = threading.Thread(
            target=self._produce, name="assay-query", daemon=True,
        )

    def start(self):
        self._thread.start()

    def _wake(self):
        try:
            self._loop.call_soon_threadsafe(self._changed.set)
        except RuntimeError:
            # Event loop has already shut down. Do not pin the worker.
            self.cancel.set()

    def _put(self, item) -> bool:
        while not self.cancel.is_set():
            left = self.deadline - time.monotonic()
            if left <= 0:
                self.cancel.set()
                return False
            try:
                self._queue.put(item, timeout=min(0.05, left))
                self._wake()
                return True
            except queue.Full:
                continue
        return False

    async def next(self, timeout: float) -> Frame | StartFailure:
        """Wait without using a threadpool executor or polling the event loop."""
        async with asyncio.timeout(timeout):
            while True:
                # Clearing before inspecting the queue prevents a missed wake.
                self._changed.clear()
                try:
                    return self._queue.get_nowait()
                except queue.Empty:
                    if self.finished.is_set():
                        # A final enqueue may have raced with the first read.
                        try:
                            return self._queue.get_nowait()
                        except queue.Empty:
                            raise StreamEnded from None
                    await self._changed.wait()

    def _produce(self):
        encoder = None
        started = False
        terminal_frame = None
        try:
            if self.cancel.is_set():
                return
            with self.factory(
                self.claims, self.query, self.cancel, self.deadline,
            ) as prepared:
                encoder = VerifiedEventEncoder(prepared.run_id)
                if not self._put(Frame(encoder.start())):
                    return
                started = True

                for event in prepared.events:
                    if self.cancel.is_set():
                        return
                    frame = Frame(encoder.accept(event), encoder.terminal)
                    if frame.terminal:
                        # The factory cleans up before the terminal is exposed.
                        # No further model work can start from a completed run.
                        terminal_frame = frame
                        break
                    if not self._put(frame):
                        return

                if terminal_frame is None and not self.cancel.is_set():
                    terminal_frame = Frame(encoder.fail("internal_error"), True)

            if terminal_frame is not None:
                self._put(terminal_frame)

        except Exception as exc:
            if not self.cancel.is_set():
                if not started:
                    failure = exc if isinstance(exc, StartFailure) else StartFailure("internal_error")
                    self._put(failure)
                elif encoder is not None and not encoder.terminal:
                    self._put(Frame(encoder.fail("internal_error"), True))
                # If cleanup raised after an encoded terminal, leave the
                # stream truncated instead of falsely reporting success.
                if not isinstance(exc, StartFailure) or started:
                    log.warning("Query producer failed (request %s)", self.claims.request_id)
        finally:
            self._release(self)
            self.finished.set()
            self._wake()


class QueryPool:
    """Non-queuing, process-local admission. Slots survive client disconnect."""

    def __init__(self, factory: RunFactory, *, capacity: int, per_workspace: int, timeout: float):
        if (type(capacity) is not int or not 1 <= capacity <= 32
                or type(per_workspace) is not int or not 1 <= per_workspace <= capacity
                or not 0 < timeout <= 610):
            raise ValueError("Invalid service capacity or deadline")
        self.factory = factory
        self.capacity = capacity
        self.per_workspace = per_workspace
        self.timeout = timeout
        self._lock = threading.Lock()
        self._jobs: set[QueryJob] = set()
        self._closing = False

    @property
    def active(self) -> int:
        with self._lock:
            return len(self._jobs)

    def start(self, claims: Claims, query: QueryRequest) -> QueryJob:
        with self._lock:
            mine = sum(j.claims.workspace_id == claims.workspace_id for j in self._jobs)
            if self._closing or len(self._jobs) >= self.capacity or mine >= self.per_workspace:
                raise Busy
            job = QueryJob(self.factory, claims, query, timeout=self.timeout, release=self._release)
            self._jobs.add(job)

        try:
            job.start()
        except BaseException:
            self._release(job)
            raise
        return job

    def _release(self, job):
        with self._lock:
            self._jobs.discard(job)

    async def shutdown(self, grace: float):
        with self._lock:
            self._closing = True
            jobs = tuple(self._jobs)

        # Stop producers and wait for their OWN thread to clean up.
        for job in jobs:
            job.cancel.set()

        deadline = time.monotonic() + grace
        while self.active and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        if self.active:
            log.warning("Query shutdown grace expired with %d active workers", self.active)
