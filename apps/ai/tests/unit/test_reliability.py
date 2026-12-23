import threading
import time

import httpx
import pytest
from botocore.exceptions import ClientError

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.ingestion.errors import EmbeddingError, IngestionError, ParseError, RecipeError, StorageError
from evalrag_ai.providers.embeddings import GeminiEmbeddings
from evalrag_ai.storage import _transient
from evalrag_ai.worker.admin import render
from evalrag_ai.worker.lifecycle import payload_ids
from evalrag_ai.worker.shutdown import ShutdownState

BASE = dict(_env_file=None, database_url_worker="postgresql://u:p@h/d", s3_bucket="bkt", s3_access_key="a", s3_secret_key="b",
            embedding_provider="fake", embedding_model="m")


def test_errors_are_permanent_unless_marked_retryable():
    assert IngestionError("x").retryable is False
    assert ParseError("x").retryable is False and RecipeError("x").retryable is False
    assert StorageError("x", retryable=True).retryable is True and EmbeddingError("x").retryable is False


def s3_error(status, code):
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")


@pytest.mark.parametrize("status,code,expected", [
    (500, "InternalError", True), (503, "ServiceUnavailable", True), (429, "SlowDown", True), (400, "RequestTimeout", True),
    (403, "AccessDenied", False), (400, "InvalidRequest", False), (404, "NoSuchBucket", False),
])
def test_s3_error_classification(status, code, expected):
    assert _transient(s3_error(status, code)) is expected


def gemini(handler):
    return GeminiEmbeddings("m", "fake-test-key", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None, max_attempts=2)


def test_gemini_error_classification():
    with pytest.raises(EmbeddingError) as transient:
        gemini(lambda r: httpx.Response(503, json={})).embed_documents(["a"])
    assert transient.value.retryable is True  # outage outlasted the in-call retries: a later retry may work
    with pytest.raises(EmbeddingError) as permanent:
        gemini(lambda r: httpx.Response(400, json={"error": {"message": "bad"}})).embed_documents(["a"])
    assert permanent.value.retryable is False
    with pytest.raises(EmbeddingError) as dims:
        gemini(lambda r: httpx.Response(200, json={"embeddings": [{"values": [1.0] * 5}]})).embed_documents(["a"])
    assert dims.value.retryable is False  # wrong dimensions are deterministic


def test_stale_threshold_must_exceed_heartbeat_interval():
    load_settings(**BASE, heartbeat_interval_seconds=10, stale_job_seconds=60)
    with pytest.raises(SettingsError, match="STALE_JOB_SECONDS"):
        load_settings(**BASE, heartbeat_interval_seconds=10, stale_job_seconds=20)


def test_payload_ids_never_raises():
    import uuid
    ws, d, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    assert payload_ids({"documentId": str(d), "indexConfigId": str(c), "workspaceId": str(ws)}, ws) == (d, c)
    assert payload_ids({"documentId": str(d), "indexConfigId": str(c), "workspaceId": str(uuid.uuid4())}, ws) is None
    assert payload_ids({"documentId": "nope"}, ws) is None and payload_ids({}, ws) is None and payload_ids(None, None) is None


def test_shutdown_drains_then_releases_after_grace():
    s = ShutdownState(grace_seconds=0.15)
    s.request("test")
    assert s.stop.is_set() and not s.release.is_set()  # draining: the current job may continue
    time.sleep(0.4)
    assert s.release.is_set()  # grace over: ask the job to stop at its next checkpoint


def test_second_signal_releases_immediately_and_zero_grace_releases_at_once():
    s = ShutdownState(grace_seconds=60)
    s.request()
    assert not s.release.is_set()
    s.request()
    assert s.release.is_set()
    s.cancel_timer()
    z = ShutdownState(0)
    z.request()
    assert z.release.is_set()


def test_admin_render_is_readable():
    info = {"counts": [{"type": "ingest_document", "status": "dead", "n": 2}], "due": {"n": 1, "oldest": 4.0}, "waiting_retry": 3,
            "running": {"n": 2, "stale": 1}, "problems": [{"id": "abc", "status": "dead", "attempts": 5, "max_attempts": 5, "last_error": "boom"}]}
    out = render(info)
    assert "ingest_document" in out and "waiting for a retry delay: 3" in out and "dead" in out and "boom" in out
