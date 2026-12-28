"""Generate a cited answer using workspace-scoped retrieval."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import json
import os
import re
import sys
import unicodedata
from uuid import UUID

import psycopg

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.config import (
    build_chat_model,
    load_generation_settings,
)
from evalrag_ai.agent.context import validate_question
from evalrag_ai.agent.errors import (
    AnswerError,
    AnswerFailed,
    RunAlreadyExists,
)
from evalrag_ai.agent.graph import stream_graph
from evalrag_ai.agent.retrievers import (
    HybridContextRetriever,
    RerankContextRetriever,
)
from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.core.logging import setup_logging
from evalrag_ai.db.tenant import connect
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.providers.llm import LLMError
from evalrag_ai.retrieval.cross_encoder import (
    DEFAULT_MODEL,
    CrossEncoderReranker,
)
from evalrag_ai.retrieval.errors import InvalidQuery, RetrievalError
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.rerank import RerankingRetriever


def _parser():
    parser = argparse.ArgumentParser(
        prog="evalrag_ai.agent.cli",
        description=__doc__,
    )

    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask")

    ask.add_argument("question")
    ask.add_argument("--workspace", required=True, type=UUID)
    ask.add_argument("--config", type=UUID)
    ask.add_argument("--request-id", type=UUID)

    ask.add_argument(
        "--mode",
        choices=("vector", "fts", "hybrid"),
        default="hybrid",
    )

    ask.add_argument("-k", "--top-k", type=int)
    ask.add_argument("--candidates", type=int, default=50)
    ask.add_argument("--pool", type=int, default=50)

    ask.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    ask.add_argument("--rerank-model", default=DEFAULT_MODEL)
    ask.add_argument("--rerank-revision")
    ask.add_argument("--rerank-offline", action="store_true")

    ask.add_argument(
        "--graph",
        action="store_true",
        help="use optional LangGraph orchestration",
    )

    ask.add_argument(
        "--agentic",
        action="store_true",
        help="classify, rewrite, grade and retry before generating",
    )

    ask.add_argument(
        "--verify",
        action="store_true",
        help="verify the answer against its evidence (needs --agentic)",
    )

    ask.add_argument(
        "--json",
        action="store_true",
        help="output only the authoritative final result",
    )

    return parser


def _one_line(value):
    clean = "".join(
        char for char in str(value)
        if unicodedata.category(char) not in ("Cc", "Cf", "Cs")
    )

    return " ".join(clean.split())


def _safe_code(value):
    if isinstance(value, str) and re.fullmatch(
        r"[a-z][a-z0-9_]{0,63}", value
    ):
        return value

    return "internal_error"


def _consume(events, *, json_output):
    streaming = False

    with closing(events):
        for event in events:
            if event.kind == "token" and not json_output:
                if not streaming:
                    print("Provisional answer (not yet validated):")
                    streaming = True

                print(event.text or "", end="", flush=True)

            elif event.kind == "error":
                raise AnswerFailed(
                    _safe_code(event.code),
                    "Answer generation failed.",
                )

            elif event.kind == "final" and event.result is not None:
                if streaming:
                    print("\n")

                return event.result

    raise AnswerFailed(
        "internal_error",
        "No authoritative answer was produced.",
    )


def _print_result(result, *, json_output):
    if json_output:
        print(json.dumps(
            asdict(result),
            default=str,
            indent=2,
            allow_nan=False,
        ))
        return

    heading = "Final refusal" if result.refused else "Final answer"

    print(f"{heading}:")
    print(result.answer)
    print(f"\nRun: {result.run_id}")

    if result.truncated:
        print("Note: the model reached its output limit.")

    if result.citations:
        print("\nCitations:")

        for citation in result.citations:
            print(
                f"[{citation.ordinal}] "
                f"{_one_line(citation.filename)} "
                f"(chunk {citation.chunk_id})"
            )
            print(f"    {_one_line(citation.snippet)}")

    print(
        f"\nRetrieval: {result.stats.retrieval_ms:.2f} ms | "
        f"Generation: {result.stats.generation_ms:.2f} ms | "
        f"Total: {result.stats.total_ms:.2f} ms"
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)


    if args.verify and not args.agentic:
        print(
            "error: invalid_options. --verify requires --agentic.",
            file=sys.stderr,
        )
        return 2

    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))

    conn = None

    try:
        question = validate_question(args.question)

        for value in (args.candidates, args.pool):
            if not 1 <= value <= 200:
                raise InvalidQuery(
                    "Candidates and pool must be between 1 and 200."
                )

        generation = load_generation_settings()
        limits = generation.to_answer_limits()

        if args.top_k is not None:
            limits = replace(limits, top_k=args.top_k)

        settings = load_settings()

        llm = build_chat_model(generation)

        embedder = (
            None if args.mode == "fts"
            else build_embedding_provider(settings)
        )

        reranker = (
            CrossEncoderReranker(
                args.rerank_model,
                revision=args.rerank_revision,
                local_files_only=args.rerank_offline,
            )
            if args.rerank
            else None
        )

        conn = connect(
            settings.database_url_worker.get_secret_value()
        )

        hybrid = HybridRetriever(conn, embedder)

        if args.rerank:
            retriever = RerankContextRetriever(
                RerankingRetriever(
                    hybrid, reranker, pool=args.pool
                ),
                mode=args.mode,
                candidates=args.candidates,
                pool=args.pool,
            )
        else:
            retriever = HybridContextRetriever(
                hybrid,
                mode=args.mode,
                candidates=args.candidates,
            )

        extra = {}

        if args.agentic:
            extra["agentic"] = generation.to_agentic_limits()

            if generation.agent_utility_model:
                extra["utility_llm"] = build_chat_model(
                    generation.model_copy(update={
                        "llm_model": generation.agent_utility_model
                    })
                )

        if args.verify:
            extra["verify"] = generation.to_verify_limits()

            if generation.judge_model:
                extra["judge_llm"] = build_chat_model(
                    generation.model_copy(update={
                        "llm_model": generation.judge_model
                    })
                )

        pipeline = AnswerPipeline(
            conn, retriever, llm, limits=limits, **extra
        )

        kwargs = {
            "index_config_id": args.config,
            "request_id": args.request_id,
        }

        events = (
            stream_graph(
                pipeline, args.workspace, question, **kwargs
            )
            if args.graph
            else pipeline.stream(
                args.workspace, question, **kwargs
            )
        )

        result = _consume(
            events, json_output=args.json
        )

        _print_result(result, json_output=args.json)

        return 0

    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    except SettingsError:
        print(
            "configuration error: check worker and LLM settings",
            file=sys.stderr,
        )
        return 1

    except RunAlreadyExists:
        print(
            "error: this request has already been recorded",
            file=sys.stderr,
        )
        return 2

    except AnswerFailed as exc:
        print(
            f"\nerror: {_safe_code(exc.code)}. "
            "Discard any provisional output.",
            file=sys.stderr,
        )
        return 2

    except EmbeddingError:
        print("error: embedding provider failed", file=sys.stderr)
        return 2

    except LLMError as exc:
        print(
            f"error: {_safe_code(exc.code)}",
            file=sys.stderr,
        )
        return 2

    except (RetrievalError, AnswerError) as exc:
        print(
            f"error: {type(exc).__name__}",
            file=sys.stderr,
        )
        return 2

    except psycopg.Error:
        print("error: database operation failed", file=sys.stderr)
        return 2

    except Exception:
        print("error: answer command failed", file=sys.stderr)
        return 2

    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                print(
                    "warning: database connection cleanup failed",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    sys.exit(main())
