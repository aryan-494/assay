"""Private query server: uvicorn evalrag_ai.main:create_app --factory."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager

import httpx
from psycopg import Error
from psycopg.conninfo import make_conninfo

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.config import build_chat_model, load_generation_settings
from evalrag_ai.agent.retrievers import HybridContextRetriever
from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.core.logging import setup_logging
from evalrag_ai.db.tenant import connect
from evalrag_ai.providers.embeddings import GeminiEmbeddings, build_embedding_provider
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.service.config import load_service_settings
from evalrag_ai.service.http import build_app
from evalrag_ai.service.runner import PipelineRunner


def create_app():
    """Validate configuration at boot; acquire DB/HTTP resources per run."""
    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))
    svc = load_service_settings()
    gen = load_generation_settings()
    worker = load_settings()

    limits = gen.to_answer_limits()
    agentic = gen.to_agentic_limits()
    verify = gen.to_verify_limits()
    options = svc.to_http_options(deadline_seconds=limits.deadline_seconds)
    mode = svc.ai_retrieval_mode

    # Fail fast on provider misconfiguration. These stateless chat adapters
    # allocate a new HTTP stream/client per invocation in the worker thread.
    llm = build_chat_model(gen)
    utility = (
        build_chat_model(gen.model_copy(update={"llm_model": gen.agent_utility_model}))
        if gen.agent_utility_model else llm
    )
    judge = (
        build_chat_model(gen.model_copy(update={"llm_model": gen.judge_model}))
        if gen.judge_model else utility
    )

    provider = worker.embedding_provider.strip().lower()
    if mode != "fts":
        if provider not in ("gemini", "fake", "hashing"):
            raise SettingsError("Unsupported service embedding provider.")
        if provider == "gemini" and (
            worker.gemini_api_key is None or not worker.gemini_api_key.get_secret_value()
        ):
            raise SettingsError("Gemini embedding key is missing.")

    try:
        dsn = make_conninfo(
            worker.database_url_worker.get_secret_value(),
            connect_timeout=5, application_name="assay-query-service",
            options="-c statement_timeout=10000 -c lock_timeout=3000 -c idle_in_transaction_session_timeout=10000",
        )
    except (Error, ValueError, TypeError):
        raise SettingsError("Invalid worker database configuration.") from None

    @contextmanager
    def pipeline_factory():
        with ExitStack() as stack:
            conn = connect(dsn)
            stack.callback(conn.close)

            if mode == "fts":
                embedder = None
            elif provider == "gemini":
                client = stack.enter_context(httpx.Client(
                    timeout=httpx.Timeout(15.0, connect=5.0),
                    trust_env=False, follow_redirects=False,
                ))
                # Avoid embedding retry amplification in a live chat request.
                embedder = GeminiEmbeddings(
                    worker.embedding_model.strip(),
                    worker.gemini_api_key.get_secret_value(),
                    batch_size=worker.embed_batch_size, client=client,
                    max_attempts=1,
                )
            else:
                embedder = build_embedding_provider(worker)

            retriever = HybridContextRetriever(
                HybridRetriever(conn, embedder),
                mode=mode, candidates=svc.ai_retrieval_candidates,
            )
            yield AnswerPipeline(
                conn, retriever, llm, limits=limits,
                agentic=agentic, verify=verify,
                utility_llm=utility, judge_llm=judge, record_runs=True,
            )

    return build_app(options, PipelineRunner(pipeline_factory))
