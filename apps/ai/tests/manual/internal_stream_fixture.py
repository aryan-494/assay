"""Loopback-only scripted private HTTP service for the Node contract check.

Uses the actual FastAPI transport, JWT verifier and encoder. No DB/model
traffic. Never use this test-only factory in production.
"""
import socket
from contextlib import contextmanager
from types import SimpleNamespace as NS
from uuid import UUID, uuid4, uuid5

import uvicorn

from evalrag_ai.service.bridge import PreparedRun
from evalrag_ai.service.http import HttpOptions, build_app

SECRET = b"contract-loopback-test-secret-only-123456789"
RUN_NAMESPACE = UUID("c5d6e092-3f41-4728-88ff-9b9a4e61d387")


@contextmanager
def factory(claims, query, cancel, deadline):
    assert query.question == "Refund कब मिलेगा? 🚀"
    assert query.top_k == 3
    assert query.history() == [{"role": "user", "content": "Order 42"}]
    rid = uuid5(RUN_NAMESPACE, f"{claims.workspace_id}:{claims.request_id}")

    def events():
        for node in ("classify", "rewrite", "retrieve", "grade", "evidence",
                     "generate", "verify", "finalize"):
            yield NS(kind="step", run_id=rid, node=node, status="start")
            yield NS(kind="step", run_id=rid, node=node, status="end", elapsed_ms=1.5)
        yield NS(kind="final", run_id=rid, result=NS(
            run_id=rid, stats=NS(run_recorded=True, total_ms=42.0),
            refused=False, truncated=False, grounded=True, route="in_scope",
            regenerations=0, answer="Refund within thirty days [1]. 🚀",
            citations=(NS(
                ordinal=1, chunk_id=uuid4(), document_id=uuid4(), filename="policy-🚀.txt",
                page_start=None, page_end=None, snippet="Refund within thirty days.", score=0.81,
            ),),
            refusal_reason=None, invalid_markers=(), malformed_markers=0,
        ))

    with_cancel = events()
    try:
        yield PreparedRun(rid, with_cancel)
    finally:
        with_cancel.close()


if __name__ == "__main__":
    app = build_app(HttpOptions(SECRET, query_timeout=10), factory)
    # Bind before advertising the port to eliminate the port-selection race.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        print(listener.getsockname()[1], flush=True)
        server = uvicorn.Server(uvicorn.Config(
            app, log_level="critical", access_log=False, lifespan="on",
        ))
        server.run(sockets=[listener])
