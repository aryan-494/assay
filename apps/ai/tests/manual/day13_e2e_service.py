"""Private test-only Uvicorn process for the cross-language Day 13 gate.

Real signed HTTP, recipe isolation, FTS, verification, and database writes.
Only the model is scripted. Never import this from production application code.
"""

import json
import os
import re
import socket
import time
from contextlib import contextmanager

import uvicorn
from psycopg.conninfo import make_conninfo

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.retrievers import HybridContextRetriever
from evalrag_ai.agent.verification import VerifyLimits
from evalrag_ai.db.tenant import connect
from evalrag_ai.providers.llm import LLMDone
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.service.http import HttpOptions, build_app
from evalrag_ai.service.runner import PipelineRunner
from helpers.agent_chat import grade_first, label, purpose_of, rewrite, verdicts


class PolicyChat:
    provider = "scripted"
    model = "day13-http-policy"

    def stream(self, request):
        purpose = purpose_of(request)
        payload = json.loads(request.user)
        question = payload.get("question", "").lower()
        if purpose == "classify":
            if "slow fixture" in question:
                # Bounded pause to make disconnect and explicit Stop observable.
                time.sleep(3)
            text = label("in_scope")
        elif purpose == "rewrite":
            query = "refunds issued days" if "refund" in question else "moon base color"
            previous = payload.get("previous_queries", [])
            if previous:
                query += f" attempt {len(previous)}"
            text = rewrite(query)
        elif purpose == "grade":
            text = grade_first(1)(request)
        elif purpose == "verify":
            text = verdicts("supported")(request)
        else:
            text = "INSUFFICIENT_CONTEXT"
            if "refund" in question:
                for passage in payload["context"]:
                    match = re.search(r"Refunds are issued within (14|21) days\.", passage["text"])
                    if match:
                        text = f"Refunds are issued within {match[1]} days [{passage['id']}]."
                        break
        yield text
        yield LLMDone(50, 10, "stop")


def create_app():
    if os.environ.get("ASSAY_SERVICE_E2E") != "1":
        raise RuntimeError("This service is an opt-in test fixture.")
    secret = os.environ["INTERNAL_JWT_SECRET"].encode()
    dsn = make_conninfo(
        os.environ["DATABASE_URL_WORKER"], connect_timeout=5,
        application_name="assay-day13-e2e",
        options="-c statement_timeout=10000 -c lock_timeout=3000",
    )

    @contextmanager
    def pipeline():
        conn = connect(dsn)
        try:
            yield AnswerPipeline(
                conn,
                HybridContextRetriever(HybridRetriever(conn, None), mode="fts"),
                PolicyChat(),
                agentic=AgenticLimits(),
                verify=VerifyLimits(),
            )
        finally:
            conn.close()

    return build_app(HttpOptions(secret), PipelineRunner(pipeline))


if __name__ == "__main__":
    app = create_app()
    # Bind once, then hand the same socket to Uvicorn. No free-port race.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        print(f"DAY13_E2E_PORT {sock.getsockname()[1]}", flush=True)
        uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False)).run(sockets=[sock])
