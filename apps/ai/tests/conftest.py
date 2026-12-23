from __future__ import annotations

import hashlib
import secrets
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from evalrag_ai.core.config import WorkerSettings, load_settings
from evalrag_ai.db.tenant import connect, tenant_tx
from evalrag_ai.providers.embeddings import FakeEmbeddings
from evalrag_ai.storage import ObjectStore, S3Settings
from evalrag_ai.worker.handlers.ingest_document import Deps
from helpers.env import get_env

PROVIDER, MODEL = "fake", "fake-model"


def pytest_collection_modifyitems(config, items):
    if get_env("DATABASE_URL_WORKER") and get_env("DATABASE_URL_OWNER"):
        return
    skip = pytest.mark.skip(reason="integration tests need DATABASE_URL_WORKER and DATABASE_URL_OWNER")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def owner():
    """Owner-role connection: used only to seed and inspect data (RLS is FORCEd, so it sets the tenant like everyone else)."""
    conn = connect(get_env("DATABASE_URL_OWNER"))  # type: ignore[arg-type]
    yield conn
    conn.close()


@pytest.fixture()
def settings() -> WorkerSettings:
    return load_settings(
        _env_file=None, database_url_worker=get_env("DATABASE_URL_WORKER"), s3_bucket="assay-test", s3_access_key="test", s3_secret_key="test",
        embedding_provider=PROVIDER, embedding_model=MODEL, heartbeat_interval_seconds=0.2,
    )


@pytest.fixture()
def s3():
    from moto import mock_aws

    with mock_aws():
        store = ObjectStore(S3Settings(bucket="assay-test", access_key="test", secret_key="test"))
        store._client.create_bucket(Bucket="assay-test")
        yield store


class SpyEmbeddings(FakeEmbeddings):
    """FakeEmbeddings that records every text it is asked to embed, with an optional hook."""

    def __init__(self) -> None:
        super().__init__(MODEL)
        self.calls: list[list[str]] = []
        self.before: Callable[[], None] | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.before:
            self.before()
        return super().embed_documents(texts)

    @property
    def texts_embedded(self) -> int:
        return sum(len(c) for c in self.calls)


@pytest.fixture()
def embedder() -> SpyEmbeddings:
    return SpyEmbeddings()


@pytest.fixture()
def deps(settings, s3, embedder) -> Deps:
    return Deps(settings, s3, embedder)


@dataclass
class Tenant:
    ws: uuid.UUID
    user: uuid.UUID
    cfg: uuid.UUID
    docs: list[uuid.UUID] = field(default_factory=list)


class Seeder:
    def __init__(self, owner, s3: ObjectStore) -> None:
        self.owner, self.s3 = owner, s3
        self.tenants: list[Tenant] = []

    def tenant(self, *, chunk_size: int = 200, overlap: int = 40, provider: str = PROVIDER, model: str = MODEL, dim: int = 768, strategy: str = "recursive") -> Tenant:
        tag = secrets.token_hex(4)
        user = self.owner.execute(
            "INSERT INTO users (email, password_hash, display_name) VALUES (%s, 'x', 'Worker Test') RETURNING id", (f"w-{tag}@worker.test",)
        ).fetchone()["id"]
        ws = self.owner.execute(
            "INSERT INTO workspaces (name, slug, created_by) VALUES ('Worker Test', %s, %s) RETURNING id", (f"w-{tag}", user)
        ).fetchone()["id"]
        with tenant_tx(self.owner, ws):
            cfg = self.owner.execute(
                """INSERT INTO index_configs (workspace_id, name, chunk_strategy, chunk_size, chunk_overlap, embedding_provider,
                                              embedding_model, embedding_dim, config_hash, is_default)
                   VALUES (%s, 'test', %s, %s, %s, %s, %s, %s, %s, true) RETURNING id""",
                (ws, strategy, chunk_size, overlap, provider, model, dim, secrets.token_bytes(32)),
            ).fetchone()["id"]
        t = Tenant(ws, user, cfg)
        self.tenants.append(t)
        return t

    def document(
        self, t: Tenant, data: bytes, *, mime: str = "text/plain", filename: str = "doc.txt", put: bool = True,
        recorded_sha: bytes | None = None, enqueue: bool = True, deleted: bool = False,
    ) -> tuple[uuid.UUID, uuid.UUID | None]:
        sha = hashlib.sha256(data).digest()
        key = f"documents/{t.ws}/{sha.hex()}"
        if put:
            self.s3.put_bytes(key, data, mime)
        with tenant_tx(self.owner, t.ws):
            doc = self.owner.execute(
                """INSERT INTO documents (workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key, deleted_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN now() END) RETURNING id""",
                (t.ws, t.user, filename, mime, len(data), recorded_sha or sha, key, deleted),
            ).fetchone()["id"]
            self.owner.execute(
                "INSERT INTO document_index_status (document_id, index_config_id, workspace_id) VALUES (%s, %s, %s)", (doc, t.cfg, t.ws)
            )
        t.docs.append(doc)
        job = None
        if enqueue:
            job = self.job(t, doc)
        return doc, job

    def job(self, t: Tenant, doc: uuid.UUID, *, payload: dict[str, Any] | None = None, workspace: uuid.UUID | None = None) -> uuid.UUID:
        from psycopg.types.json import Jsonb

        body = payload if payload is not None else {"workspaceId": str(t.ws), "documentId": str(doc), "indexConfigId": str(t.cfg), "reason": "upload"}
        return self.owner.execute(
            "INSERT INTO jobs (workspace_id, type, payload, dedupe_key) VALUES (%s, 'ingest_document', %s, %s) RETURNING id",
            (workspace or t.ws, Jsonb(body), f"ingest:{doc}:{uuid.uuid4().hex[:6]}"),
        ).fetchone()["id"]

    def cleanup(self) -> None:
        for t in self.tenants:
            self.owner.execute("DELETE FROM workspaces WHERE id = %s", (t.ws,))
            self.owner.execute("DELETE FROM users WHERE id = %s", (t.user,))


@pytest.fixture()
def seed(owner, s3) -> Iterator[Seeder]:
    s = Seeder(owner, s3)
    yield s
    s.cleanup()


@pytest.fixture()
def q(owner):
    """q(tenant, sql, params) -> rows, read inside the tenant's RLS scope."""

    def run(t: Tenant, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with tenant_tx(owner, t.ws):
            return owner.execute(sql, params).fetchall()

    return run


@pytest.fixture()
def worker_conn():
    conn = connect(get_env("DATABASE_URL_WORKER"))  # type: ignore[arg-type]
    yield conn
    conn.close()


@pytest.fixture()
def conn2():
    """A second worker-role connection, for tests that need two workers at once."""
    conn = connect(get_env("DATABASE_URL_WORKER"))  # type: ignore[arg-type]
    yield conn
    conn.close()


@pytest.fixture()
def store_down(deps):
    """store_down(error) makes downloads raise that error; store_down(None) restores them."""
    original = deps.store.get_bytes

    def install(error: Exception | None) -> None:
        def broken(*a, **kw):
            raise error  # type: ignore[misc]

        deps.store.get_bytes = original if error is None else broken  # type: ignore[method-assign]

    yield install
    deps.store.get_bytes = original  # type: ignore[method-assign]
