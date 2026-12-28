"""Short-transaction persistence for generation runs and LLM calls."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID, uuid4, uuid5

import psycopg
from psycopg import pq
from psycopg.types.json import Jsonb

from evalrag_ai.agent.context import validate_question
from evalrag_ai.agent.errors import (
    RunAlreadyExists,
    RunPersistenceError,
)
from evalrag_ai.providers.llm import MAX_USAGE_TOKENS
from evalrag_ai.retrieval.errors import (
    IndexConfigNotFound,
    InvalidQuery,
)
from evalrag_ai.db.tenant import tenant_tx


# This namespace is part of the persistent request-id contract.
_RUN_NAMESPACE = UUID("c5d6e092-3f41-4728-88ff-9b9a4e61d387")

_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{0,79}")

_MAX_CONFIG_CHARS = 16_000
_MAX_ANSWER_CHARS = 100_000


def _uuid(value, name):
    if not isinstance(value, UUID):
        raise InvalidQuery(f"Invalid {name}.")


def _idle(conn):
    if conn.info.transaction_status != pq.TransactionStatus.IDLE:
        raise RunPersistenceError(
            "Run persistence requires an idle database connection."
        )


def _counter(value, name, *, optional=False):
    if value is None and optional:
        return

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= MAX_USAGE_TOKENS
    ):
        raise RunPersistenceError(f"Invalid {name}.")


@dataclass(frozen=True, slots=True)
class GenerationCall:
    provider: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self):
        for value in (self.provider, self.model):
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 200
                or any(ord(char) < 32 for char in value)
            ):
                raise RunPersistenceError(
                    "Invalid generation provider metadata."
                )

        _counter(self.latency_ms, "generation latency")

        _counter(
            self.input_tokens,
            "input token usage",
            optional=True,
        )

        _counter(
            self.output_tokens,
            "output token usage",
            optional=True,
        )


UTILITY_PURPOSES = frozenset({"classify", "rewrite", "grade"})


@dataclass(frozen=True, slots=True)
class LLMCallRecord:
    """One logical utility-model invocation (not an HTTP attempt).

    A repair attempt is its own logical call with `repair=True`.
    """

    purpose: str
    provider: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    repair: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.purpose, str)
            or self.purpose not in UTILITY_PURPOSES
            or not isinstance(self.repair, bool)
        ):
            raise RunPersistenceError(
                "Invalid utility call metadata."
            )

        # Reuses the provider/model/usage validation.
        GenerationCall(
            self.provider,
            self.model,
            self.latency_ms,
            self.input_tokens,
            self.output_tokens,
        )


_MAX_CALLS = 64


def _summary(value):
    if value is None:
        return None

    if (
        not isinstance(value, dict)
        or len(value) > 32
        or not all(
            isinstance(k, str)
            and _ERROR_CODE.fullmatch(k)
            and (
                isinstance(v, (bool, int))
                or (isinstance(v, str) and len(v) <= 64)
            )
            for k, v in value.items()
        )
    ):
        raise RunPersistenceError("Invalid run summary.")

    return value


def run_id_for(
    workspace_id: UUID,
    request_id: UUID | None,
) -> UUID:
    _uuid(workspace_id, "workspace")

    if request_id is None:
        return uuid4()

    _uuid(request_id, "request ID")

    return uuid5(
        _RUN_NAMESPACE,
        f"{workspace_id}:{request_id}",
    )


def resolve_index_config(
    conn,
    workspace_id: UUID,
    index_config_id: UUID | None,
) -> UUID:
    _uuid(workspace_id, "workspace")

    if index_config_id is not None:
        _uuid(index_config_id, "index recipe")

    _idle(conn)

    try:
        with tenant_tx(conn, workspace_id):
            row = conn.execute(
                """
                SELECT id
                FROM index_configs
                WHERE workspace_id = %s
                  AND (
                    id = %s
                    OR (%s::uuid IS NULL AND is_default)
                  )
                """,
                (
                    workspace_id,
                    index_config_id,
                    index_config_id,
                ),
            ).fetchone()

    except psycopg.Error:
        raise RunPersistenceError(
            "Could not resolve the index recipe."
        ) from None

    if row is None:
        raise IndexConfigNotFound(
            "That index recipe does not exist in this workspace."
        )

    return row["id"]


def start_run(
    conn,
    workspace_id: UUID,
    run_id: UUID,
    index_config_id: UUID,
    pipeline_config: dict,
    question: str,
) -> None:
    _uuid(workspace_id, "workspace")
    _uuid(run_id, "run ID")
    _uuid(index_config_id, "index recipe")

    question = validate_question(question)

    if not isinstance(pipeline_config, dict):
        raise RunPersistenceError(
            "Invalid pipeline configuration."
        )

    try:
        encoded = json.dumps(
            pipeline_config,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise RunPersistenceError(
            "Invalid pipeline configuration."
        ) from None

    if len(encoded) > _MAX_CONFIG_CHARS:
        raise RunPersistenceError(
            "Pipeline configuration exceeded its size limit."
        )

    _idle(conn)

    try:
        with tenant_tx(conn, workspace_id):
            # The recipe's FK alone does not establish tenant ownership.
            recipe = conn.execute(
                """
                SELECT id
                FROM index_configs
                WHERE workspace_id = %s
                  AND id = %s
                """,
                (workspace_id, index_config_id),
            ).fetchone()

            if recipe is None:
                raise IndexConfigNotFound(
                    "That index recipe does not exist in this workspace."
                )

            row = conn.execute(
                """
                INSERT INTO query_runs (
                    id,
                    workspace_id,
                    source,
                    index_config_id,
                    pipeline_config,
                    question,
                    status
                )
                VALUES (
                    %s, %s, 'chat', %s, %s, %s, 'running'
                )
                ON CONFLICT (id) DO NOTHING
                RETURNING id
                """,
                (
                    run_id,
                    workspace_id,
                    index_config_id,
                    Jsonb(pipeline_config),
                    question,
                ),
            ).fetchone()

            if row is None:
                raise RunAlreadyExists(
                    "This request cannot be started again."
                )

    except psycopg.Error:
        raise RunPersistenceError(
            "The generation run could not be started."
        ) from None


def finish_run(
    conn,
    workspace_id: UUID,
    run_id: UUID,
    *,
    status: str,
    answer: str | None,
    refused: bool,
    error: str | None,
    latency_ms: int,
    call: GenerationCall | None = None,
    calls: Sequence[LLMCallRecord] = (),
    summary: dict | None = None,
    retrieval_retries: int = 0,
) -> None:
    """Atomically finalize a running row and its logical LLM invocation."""

    _uuid(workspace_id, "workspace")
    _uuid(run_id, "run ID")

    _counter(latency_ms, "run latency")

    if (
        type(retrieval_retries) is not int
        or not 0 <= retrieval_retries <= 3
    ):
        raise RunPersistenceError("Invalid retrieval retry count.")

    if not isinstance(refused, bool):
        raise RunPersistenceError(
            "Invalid run refusal status."
        )

    if status == "succeeded":
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or len(answer) > _MAX_ANSWER_CHARS
            or chr(0) in answer
            or error is not None
        ):
            raise RunPersistenceError(
                "Invalid successful run result."
            )

    elif status == "failed":
        if (
            answer is not None
            or refused
            or not isinstance(error, str)
            or not _ERROR_CODE.fullmatch(error)
        ):
            raise RunPersistenceError(
                "Invalid failed run result."
            )

    else:
        raise RunPersistenceError(
            "Invalid terminal run status."
        )

    if call is not None and not isinstance(call, GenerationCall):
        raise RunPersistenceError(
            "Invalid generation call metadata."
        )

    if (
        not isinstance(calls, (list, tuple))
        or len(calls) > _MAX_CALLS
        or not all(isinstance(c, LLMCallRecord) for c in calls)
    ):
        raise RunPersistenceError(
            "Invalid utility call records."
        )

    summary = _summary(summary)

    # Existing schema requires integer counters. Store zero when
    # unknown, but retain explicit availability flags in run metadata.
    # Run totals cover every logical call recorded for the run.
    input_tokens = (
        call.input_tokens or 0 if call else 0
    ) + sum(c.input_tokens or 0 for c in calls)
    output_tokens = (
        call.output_tokens or 0 if call else 0
    ) + sum(c.output_tokens or 0 for c in calls)

    _counter(input_tokens, "total input tokens")
    _counter(output_tokens, "total output tokens")

    usage_metadata = {
        "generation_attempted": call is not None,
        "generation_usage": (
            {
                "input_known": call.input_tokens is not None,
                "output_known": call.output_tokens is not None,
                "price_known": False,
            }
            if call else None
        ),
    }

    if calls:
        usage_metadata["utility_calls"] = [
            {
                "purpose": c.purpose,
                "repair": c.repair,
                "input_known": c.input_tokens is not None,
                "output_known": c.output_tokens is not None,
                "price_known": False,
            }
            for c in calls
        ]

    if summary is not None:
        usage_metadata["agent"] = summary

    _idle(conn)

    try:
        with tenant_tx(conn, workspace_id):
            row = conn.execute(
                """
                UPDATE query_runs
                SET status = %s,
                    answer = %s,
                    refused = %s,
                    error = %s,
                    latency_ms = %s,
                    retrieval_retries = %s,
                    input_tokens = %s,
                    output_tokens = %s,
                    pipeline_config = pipeline_config || %s,
                    finished_at = now()
                WHERE id = %s
                  AND workspace_id = %s
                  AND status = 'running'
                RETURNING id
                """,
                (
                    status,
                    answer,
                    refused,
                    error,
                    latency_ms,
                    retrieval_retries,
                    input_tokens,
                    output_tokens,
                    Jsonb(usage_metadata),
                    run_id,
                    workspace_id,
                ),
            ).fetchone()

            if row is None:
                raise RunPersistenceError(
                    "The generation run could not be finalized."
                )

            for record in calls:
                conn.execute(
                    """
                    INSERT INTO llm_calls (
                        workspace_id,
                        run_id,
                        purpose,
                        provider,
                        model,
                        input_tokens,
                        output_tokens,
                        latency_ms,
                        cost_usd,
                        price_known
                    )
                    VALUES (
                        %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        0, false
                    )
                    """,
                    (
                        workspace_id,
                        run_id,
                        record.purpose,
                        record.provider,
                        record.model,
                        record.input_tokens or 0,
                        record.output_tokens or 0,
                        record.latency_ms,
                    ),
                )

            if call is not None:
                conn.execute(
                    """
                    INSERT INTO llm_calls (
                        workspace_id,
                        run_id,
                        purpose,
                        provider,
                        model,
                        input_tokens,
                        output_tokens,
                        latency_ms,
                        cost_usd,
                        price_known
                    )
                    VALUES (
                        %s, %s, 'generate',
                        %s, %s, %s, %s, %s,
                        0, false
                    )
                    """,
                    (
                        workspace_id,
                        run_id,
                        call.provider,
                        call.model,
                        call.input_tokens or 0,
                        call.output_tokens or 0,
                        call.latency_ms,
                    ),
                )

    except psycopg.Error:
        raise RunPersistenceError(
            "The generation run could not be finalized."
        ) from None
