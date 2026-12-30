"""Adapt the existing verified pipeline to a request-scoped service run."""

from __future__ import annotations

import time
from contextlib import closing, contextmanager

import psycopg

from evalrag_ai.agent.errors import RunAlreadyExists, RunPersistenceError
from evalrag_ai.retrieval.errors import IndexConfigNotFound, InvalidQuery
from evalrag_ai.service.bridge import PreparedRun, StartFailure


class PipelineRunner:
    """The producer thread opens, drives, aborts, and closes its own pipeline.

    Prepare the run before HTTP headers: a cross-tenant/missing recipe or a
    reused request id is an HTTP error, not an SSE success.
    """

    def __init__(self, pipeline_factory):
        self.pipeline_factory = pipeline_factory

    @contextmanager
    def __call__(self, claims, query, cancel, deadline):
        if time.monotonic() >= deadline or cancel.is_set():
            raise StartFailure("deadline_exceeded")

        try:
            with self.pipeline_factory() as pipeline:
                # The HTTP service must never downgrade to the old provisional
                # streaming path or disable durable recording.
                if pipeline.verify is None or pipeline.agentic is None or not pipeline.record_runs:
                    raise StartFailure("service_unavailable")

                if time.monotonic() >= deadline or cancel.is_set():
                    raise StartFailure("deadline_exceeded")

                run = pipeline.new_run(
                    claims.workspace_id, query.question,
                    index_config_id=query.index_config_id,
                    top_k=query.top_k, request_id=claims.request_id,
                    history=query.history(),
                )

                # Only the Event is shared with the HTTP coroutine. The run
                # itself stays on this thread, including DB finalization.
                run.cancel_requested = cancel
                run.deadline = min(run.deadline, deadline)
                try:
                    if cancel.is_set() or time.monotonic() >= deadline:
                        raise StartFailure("deadline_exceeded")
                    with closing(run.drive()) as events:
                        yield PreparedRun(run.run_id, events)
                except Exception:
                    if not run.closed:
                        if time.monotonic() >= deadline:
                            run.abort("llm_timeout")
                        elif cancel.is_set():
                            run.abort("cancelled")
                        else:
                            run.abort("internal_error")
                    raise
                finally:
                    if not run.closed:
                        run.abort(
                            "llm_timeout" if time.monotonic() >= deadline
                            else "cancelled" if cancel.is_set()
                            else "internal_error"
                        )

        except IndexConfigNotFound:
            raise StartFailure("recipe_not_found") from None
        except RunAlreadyExists:
            raise StartFailure("request_conflict") from None
        except InvalidQuery:
            raise StartFailure("invalid_request") from None
        except (RunPersistenceError, psycopg.Error):
            raise StartFailure("service_unavailable") from None
