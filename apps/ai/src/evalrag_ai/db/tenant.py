"""Database connection and tenant context for the worker."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

import psycopg
from psycopg.rows import dict_row


def connect(url: str) -> psycopg.Connection:
    """Autocommit connection returning dict rows. Transactions are always explicit (`with conn.transaction()`)."""
    return psycopg.connect(url, autocommit=True, row_factory=dict_row)  # type: ignore[arg-type]


@contextmanager
def tenant_tx(conn: psycopg.Connection, workspace_id: UUID | str) -> Iterator[psycopg.Connection]:
    """One transaction with row-level security scoped to a workspace.

    `set_config(..., true)` is local to the transaction, so the tenant can never leak to the next one.
    """
    with conn.transaction():
        conn.execute("SELECT set_config('app.workspace_id', %s, true)", (str(workspace_id),))
        yield conn
