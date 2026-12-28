"""Durable, content-free execution-step telemetry for agentic runs.

Each finished node becomes one `run_steps` row, written in its own
short transaction between model calls (never while a stream is open).
Writes are best-effort: a failure is counted, logged without content,
and never fails the run. Rows hold counters and fixed labels only;
`runs.safe_metadata` rejects any string that could carry prose.

Limits: a process killed abruptly (SIGKILL, power loss) leaves the
completed steps already committed, but the run row stays `running` and
the interrupted node has no row.
"""

from __future__ import annotations

import logging

from evalrag_ai.agent import runs


log = logging.getLogger(__name__)


class TelemetryMixin:
    _step_seq = 0
    steps_recorded = 0
    steps_dropped = 0
    _open = None  # (node, started, input_data)
    _step_failed = False
    _step_skipped = False

    def _telemetry_start(self, node, data=None):
        self._open = (node, self.p.clock(), data)
        self._step_failed = False
        self._step_skipped = False

    def _telemetry_end(self, node, elapsed, data):
        if self._open is None or self._open[0] != node:
            return

        _, _, input_data = self._open
        self._open = None

        if elapsed is None:
            elapsed = 0

        status = (
            "error" if self._step_failed or self.error is not None
            else "skipped" if self._step_skipped
            else "ok"
        )

        self._write_step(node, status, elapsed, input_data, data)

    def _telemetry_flush(self):
        """Write a node left open by cancellation or failure."""

        if self._open is None:
            return

        node, started, input_data = self._open
        self._open = None

        status = "error" if self.error else "ok"

        interrupted = (
            {"interrupted": True}
            if self.error and node != "finalize" else None
        )

        self._write_step(
            node,
            status,
            self._ms(started),
            input_data,
            self._step_output(node, interrupted),
        )

    def _write_step(self, node, status, elapsed, input_data, data):
        if not self.p.record_runs:
            return

        index = self._step_seq
        self._step_seq += 1

        try:
            written = runs.record_step(
                self.p.conn,
                self.ws,
                self.run_id,
                index=index,
                node=node,
                status=status,
                duration_ms=elapsed,
                input=input_data,
                output=data,
            )
        except Exception:
            written = False
            log.warning(
                "Could not record a run step for run %s",
                self.run_id,
            )

        if written:
            self.steps_recorded += 1
        else:
            self.steps_dropped += 1
