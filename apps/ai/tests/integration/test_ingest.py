import pytest
from helpers.files import make_docx, make_pdf

from evalrag_ai.worker.handlers.ingest_document import run_ingest_job
from evalrag_ai.worker.queue import claim_job

pytestmark = pytest.mark.integration
PDF, DOCX = "application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

BODY = "\n\n".join(f"Paragraph {i}. " + "The retrieval pipeline stores chunks with offsets. " * 3 for i in range(12))


def run(worker_conn, deps, t):
    job = claim_job(worker_conn, "w-test", workspace_ids=[t.ws])
    assert job is not None
    return run_ingest_job(worker_conn, job, "w-test", deps)


def state(q, t, doc):
    d = q(t, "SELECT status, error, page_count, parsed_text_key, parse_version FROM documents WHERE id = %s", (doc,))[0]
    i = q(t, "SELECT status, chunk_count, error FROM document_index_status WHERE document_id = %s", (doc,))[0]
    return d, i


def test_pdf_becomes_ready_with_valid_offsets_and_embeddings(seed, worker_conn, deps, q, owner, s3):
    t = seed.tenant()
    pages = [[f"Page {p} line {i} about quarterly retrieval metrics and recall." for i in range(1, 15)] for p in (1, 2, 3)]
    doc, job = seed.document(t, make_pdf(pages), mime=PDF, filename="report.pdf")
    before = owner.execute("SELECT corpus_version FROM workspaces WHERE id = %s", (t.ws,)).fetchone()["corpus_version"]

    assert run(worker_conn, deps, t) == "succeeded"

    d, i = state(q, t, doc)
    assert d["status"] == "ready" and d["page_count"] == 3 and d["parse_version"] == "1" and d["error"] is None
    chunks = q(t, "SELECT ordinal, content, char_start, char_end, page_start, page_end, workspace_id, index_config_id FROM chunks WHERE document_id = %s ORDER BY ordinal", (doc,))
    assert len(chunks) > 3 and i["status"] == "ready" and i["chunk_count"] == len(chunks)
    # offsets index into the normalized text that was stored next to the original
    parsed = s3._client.get_object(Bucket="assay-test", Key=d["parsed_text_key"])["Body"].read().decode()
    for c in chunks:
        assert c["content"] == parsed[c["char_start"] : c["char_end"]]
        assert c["workspace_id"] == t.ws and c["index_config_id"] == t.cfg
    assert chunks[0]["page_start"] == 1 and chunks[-1]["page_end"] == 3
    assert [c["ordinal"] for c in chunks] == list(range(len(chunks)))
    n_emb = q(t, "SELECT count(*) n FROM chunk_embeddings WHERE index_config_id = %s AND workspace_id = %s", (t.cfg, t.ws))[0]["n"]
    assert n_emb == len(chunks)
    dim = q(t, "SELECT vector_dims(embedding) d FROM chunk_embeddings LIMIT 1")[0]["d"]
    assert dim == 768
    job_row = owner.execute("SELECT status, locked_by, finished_at, last_error FROM jobs WHERE id = %s", (job,)).fetchone()
    assert job_row["status"] == "succeeded" and job_row["finished_at"] and job_row["last_error"] is None and job_row["locked_by"] is None
    assert owner.execute("SELECT corpus_version FROM workspaces WHERE id = %s", (t.ws,)).fetchone()["corpus_version"] == before + 1


@pytest.mark.parametrize(
    "mime,name,data",
    [
        (DOCX, "a.docx", make_docx(["Heading text", BODY[:600]], table=[["k", "v"], ["x", "y"]])),
        ("text/markdown", "a.md", ("# Title\n\n" + BODY).encode()),
        ("text/plain", "a.txt", BODY.encode()),
    ],
)
def test_other_formats(seed, worker_conn, deps, q, s3, mime, name, data):
    t = seed.tenant()
    doc, _ = seed.document(t, data, mime=mime, filename=name)
    assert run(worker_conn, deps, t) == "succeeded"
    d, i = state(q, t, doc)
    assert d["status"] == i["status"] == "ready"
    parsed = s3._client.get_object(Bucket="assay-test", Key=d["parsed_text_key"])["Body"].read().decode()
    for c in q(t, "SELECT content, char_start, char_end FROM chunks WHERE document_id = %s", (doc,)):
        assert c["content"] == parsed[c["char_start"] : c["char_end"]]


def test_rerun_is_idempotent_and_uses_the_cache(seed, worker_conn, deps, embedder, q):
    t = seed.tenant()
    doc, _ = seed.document(t, BODY.encode())
    assert run(worker_conn, deps, t) == "succeeded"
    ids = [r["id"] for r in q(t, "SELECT id FROM chunks WHERE document_id = %s ORDER BY ordinal", (doc,))]
    first_calls = embedder.texts_embedded
    assert first_calls > 0
    seed.job(t, doc)  # e.g. a reindex
    assert run(worker_conn, deps, t) == "succeeded"
    assert [r["id"] for r in q(t, "SELECT id FROM chunks WHERE document_id = %s ORDER BY ordinal", (doc,))] == ids  # same rows, no duplicates
    assert embedder.texts_embedded == first_calls  # nothing embedded twice
    assert q(t, "SELECT count(*) n FROM chunk_embeddings WHERE workspace_id = %s", (t.ws,))[0]["n"] == len(ids)


def test_identical_chunk_text_is_embedded_once(seed, worker_conn, deps, embedder, q):
    t = seed.tenant(chunk_size=100, overlap=0)
    doc, _ = seed.document(t, ("Same sentence repeated here. " * 40).encode())
    run(worker_conn, deps, t)
    total = q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"]
    assert embedder.texts_embedded < total  # repeated chunk texts share one vector
    assert q(t, "SELECT count(*) n FROM chunk_embeddings WHERE workspace_id = %s", (t.ws,))[0]["n"] == total


def test_cache_is_shared_across_documents_but_not_workspaces(seed, worker_conn, deps, embedder):
    a, b = seed.tenant(), seed.tenant()
    shared = ("Reusable paragraph about embeddings. " * 6).encode()
    seed.document(a, shared + b" tail A")
    run(worker_conn, deps, a)
    after_a = embedder.texts_embedded
    seed.document(a, shared + b" tail B")
    run(worker_conn, deps, a)
    assert 0 < embedder.texts_embedded - after_a < after_a + 5  # overlapping text reused inside workspace a
    seed.document(b, shared + b" tail A")
    before_b = embedder.texts_embedded
    run(worker_conn, deps, b)
    assert embedder.texts_embedded - before_b >= after_a  # workspace b cannot see a's cache


def test_soft_deleted_document_is_skipped(seed, worker_conn, deps, embedder, q, owner):
    t = seed.tenant()
    doc, job = seed.document(t, BODY.encode(), deleted=True)
    assert run(worker_conn, deps, t) == "canceled"
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    assert q(t, "SELECT count(*) n FROM chunk_embeddings WHERE workspace_id = %s", (t.ws,))[0]["n"] == 0
    assert embedder.texts_embedded == 0
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (job,)).fetchone()["status"] == "canceled"


def test_deleted_while_embedding_writes_nothing(seed, worker_conn, deps, embedder, q, owner):
    t = seed.tenant()
    doc, job = seed.document(t, BODY.encode())

    def delete_now():
        from evalrag_ai.db.tenant import tenant_tx
        with tenant_tx(owner, t.ws):
            owner.execute("UPDATE documents SET deleted_at = now() WHERE id = %s", (doc,))

    embedder.before = delete_now
    assert run(worker_conn, deps, t) == "canceled"
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    assert q(t, "SELECT count(*) n FROM chunk_embeddings WHERE workspace_id = %s", (t.ws,))[0]["n"] == 0
    assert q(t, "SELECT count(*) n FROM embedding_cache WHERE workspace_id = %s", (t.ws,))[0]["n"] == 0
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (job,)).fetchone()["status"] == "canceled"


FAILURES = [
    ("malformed pdf", dict(data=b"%PDF-1.4 not really", mime=PDF), "could not be read"),
    ("scanned pdf", dict(data=make_pdf([[], []]), mime=PDF), "No extractable text"),
    ("bad docx", dict(data=b"PK\x03\x04junk", mime=DOCX), "DOCX could not be read"),
    ("invalid utf8", dict(data=b"\xff\xfe\x00bad", mime="text/plain"), "UTF-8"),
    ("whitespace only", dict(data=b" \n \n", mime="text/plain"), "No extractable text"),
    ("unsupported type", dict(data=b"zip", mime="application/zip"), "Unsupported file type"),
    ("missing object", dict(data=b"hello there", put=False), "missing from object storage"),
    ("wrong recorded hash", dict(data=b"hello there", recorded_sha=b"\x01" * 32), "SHA-256"),
]


@pytest.mark.parametrize("name,kw,message", FAILURES, ids=[f[0] for f in FAILURES])
def test_failures_are_recorded_and_leave_nothing(seed, worker_conn, deps, q, owner, name, kw, message):
    t = seed.tenant()
    data = kw.pop("data")
    doc, job = seed.document(t, data, **kw)
    assert run(worker_conn, deps, t) == "failed"
    d, i = state(q, t, doc)
    assert d["status"] == i["status"] == "failed" and message in d["error"] and message in i["error"]
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    row = owner.execute("SELECT status, last_error, finished_at, attempts FROM jobs WHERE id = %s", (job,)).fetchone()
    assert row["status"] == "failed" and message in row["last_error"] and row["finished_at"] and row["attempts"] == 1


def test_recipe_problems_fail_cleanly(seed, worker_conn, deps, q):
    for kwargs, message in [
        (dict(model="other-model"), "expects embeddings from fake/other-model"),
        (dict(provider="gemini"), "expects embeddings from gemini/fake-model"),
        (dict(strategy="token"), "not implemented"),
    ]:
        t = seed.tenant(**kwargs)
        doc, _ = seed.document(t, BODY.encode())
        assert run(worker_conn, deps, t) == "failed"
        assert message in state(q, t, doc)[1]["error"]
        assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0


def test_provider_failure_writes_no_partial_chunks(seed, worker_conn, deps, embedder, q):
    from evalrag_ai.ingestion.errors import EmbeddingError

    t = seed.tenant()
    doc, _ = seed.document(t, BODY.encode())

    def boom():
        raise EmbeddingError("Gemini embeddings request failed (HTTP 500).")

    embedder.before = boom
    assert run(worker_conn, deps, t) == "failed"
    d, i = state(q, t, doc)
    assert d["status"] == "failed" and "HTTP 500" in i["error"]
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0


def test_unexpected_exception_is_not_leaked_to_the_user(seed, worker_conn, deps, embedder, q):
    t = seed.tenant()
    doc, _ = seed.document(t, BODY.encode())
    embedder.before = lambda: (_ for _ in ()).throw(RuntimeError("password=hunter2 host=internal-db"))
    assert run(worker_conn, deps, t) == "failed"
    err = state(q, t, doc)[0]["error"]
    assert "hunter2" not in err and "worker log" in err


def test_payload_and_tenant_checks(seed, worker_conn, deps, q, owner):
    a, b = seed.tenant(), seed.tenant()
    doc_b, _ = seed.document(b, BODY.encode(), enqueue=False)
    # job in workspace A pointing at workspace B's document: RLS hides it, so it fails and B is untouched
    job = seed.job(a, doc_b, payload={"workspaceId": str(a.ws), "documentId": str(doc_b), "indexConfigId": str(a.cfg)})
    assert run(worker_conn, deps, a) == "failed"
    assert "does not exist in this workspace" in owner.execute("SELECT last_error FROM jobs WHERE id = %s", (job,)).fetchone()["last_error"]
    assert q(b, "SELECT status FROM documents WHERE id = %s", (doc_b,))[0]["status"] == "uploaded"
    assert q(b, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc_b,))[0]["n"] == 0
    # payload claims another workspace
    job2 = seed.job(a, doc_b, payload={"workspaceId": str(b.ws), "documentId": str(doc_b), "indexConfigId": str(a.cfg)})
    assert run(worker_conn, deps, a) == "failed"
    assert "different workspace" in owner.execute("SELECT last_error FROM jobs WHERE id = %s", (job2,)).fetchone()["last_error"]
    # garbage payload
    job3 = seed.job(a, doc_b, payload={"documentId": "not-a-uuid"})
    assert run(worker_conn, deps, a) == "failed"
    assert "valid documentId" in owner.execute("SELECT last_error FROM jobs WHERE id = %s", (job3,)).fetchone()["last_error"]


def test_changed_text_replaces_stale_vectors(seed, worker_conn, deps, q, owner):
    """If a chunk row keeps its id but its text changes (new parser), the old vector must not survive."""
    t = seed.tenant()
    doc, _ = seed.document(t, BODY.encode())
    run(worker_conn, deps, t)
    from evalrag_ai.db.tenant import tenant_tx
    with tenant_tx(owner, t.ws):  # simulate an older parse: different text under the same ordinal and id
        owner.execute("UPDATE chunks SET content = 'old text', content_sha256 = decode(repeat('ab', 32), 'hex') WHERE document_id = %s AND ordinal = 0", (doc,))
        owner.execute("UPDATE chunk_embeddings SET embedding = (SELECT embedding FROM chunk_embeddings OFFSET 1 LIMIT 1) WHERE chunk_id = (SELECT id FROM chunks WHERE document_id = %s AND ordinal = 0)", (doc,))
    old_id = q(t, "SELECT id FROM chunks WHERE document_id = %s AND ordinal = 0", (doc,))[0]["id"]
    seed.job(t, doc)
    assert run(worker_conn, deps, t) == "succeeded"
    row = q(t, "SELECT id, content FROM chunks WHERE document_id = %s AND ordinal = 0", (doc,))[0]
    assert row["id"] == old_id and row["content"] != "old text"
    same = q(t, """SELECT count(*) n FROM chunk_embeddings e JOIN embedding_cache c ON c.workspace_id = e.workspace_id AND c.embedding = e.embedding
                   JOIN chunks k ON k.id = e.chunk_id AND k.content_sha256 = c.content_sha256 WHERE k.document_id = %s""", (doc,))[0]["n"]
    assert same == q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"]
