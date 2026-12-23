"""Keeps jobs.heartbeat_at fresh while a job runs, on its own connection.

Also notices when this worker has LOST the job (the reaper gave it away): the update then matches no row, `lost` is
set, and the handler stops at its next checkpoint instead of finishing work nobody will accept.
"""
from __future__ import annotations

import logging
import threading
from uuid import UUID

from evalrag_ai.core.logging import kv
from evalrag_ai.db.tenant import connect

log = logging.getLogger(__name__)


class Heartbeat:
    def __init__(self, database_url: str, worker_id: str, interval: float) -> None:
        self._url, self._worker, self._interval = database_url, worker_id, interval
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def start(self, job_id: UUID) -> None:
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(job_id, self._stop, self._lost), name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self, job_id: UUID, stop: threading.Event, lost: threading.Event) -> None:
        try:
            conn = connect(self._url)
        except Exception:
            log.warning("heartbeat could not connect " + kv(job=job_id))
            return
        try:
            while not stop.wait(self._interval):
                try:
                    cur = conn.execute(
                        "UPDATE jobs SET heartbeat_at = now() WHERE id = %s AND status = 'running' AND locked_by = %s",
                        (job_id, self._worker),
                    )
                    if cur.rowcount == 0:
                        log.warning("job ownership lost " + kv(job=job_id, worker=self._worker))
                        lost.set()
                        return
                except Exception:
                    log.warning("heartbeat update failed " + kv(job=job_id))
        finally:
            conn.close()
