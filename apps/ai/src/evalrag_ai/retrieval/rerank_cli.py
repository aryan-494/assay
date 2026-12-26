"""Read-only retrieval with explicitly enabled cross-encoder reranking."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from uuid import UUID

import psycopg

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.core.logging import setup_logging
from evalrag_ai.db.tenant import connect
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.retrieval.cross_encoder import DEFAULT_MODEL, CrossEncoderReranker
from evalrag_ai.retrieval.errors import RetrievalError
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.rerank import RerankingRetriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evalrag_ai.retrieval.rerank_cli",
        description=__doc__,
    )

    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search")

    search.add_argument("question")
    search.add_argument("--workspace", required=True, type=UUID)
    search.add_argument("--config", type=UUID)
    search.add_argument(
        "--mode",
        choices=("vector", "fts", "hybrid"),
        default="hybrid",
    )
    search.add_argument("-k", "--top-k", type=int, default=5)
    search.add_argument("--candidates", type=int, default=50)
    search.add_argument("--pool", type=int, default=50)
    search.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="explicitly enable cross-encoder reranking",
    )
    search.add_argument("--model", default=DEFAULT_MODEL)
    search.add_argument("--revision")
    search.add_argument(
        "--offline",
        action="store_true",
        help="load cross-encoder from local cache only",
    )
    search.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))

    conn = None

    try:
        settings = load_settings()

        embedder = (
            None
            if args.mode == "fts"
            else build_embedding_provider(settings)
        )

        reranker = (
            CrossEncoderReranker(
                args.model,
                local_files_only=args.offline,
                revision=args.revision,
            )
            if args.rerank
            else None
        )

        conn = connect(
            settings.database_url_worker.get_secret_value()
        )

        result = RerankingRetriever(
            HybridRetriever(conn, embedder),
            reranker,
            pool=args.pool,
        ).retrieve(
            args.workspace,
            args.question,
            mode=args.mode,
            top_k=args.top_k,
            candidates=args.candidates,
            index_config_id=args.config,
            rerank=args.rerank,
        )

    except SettingsError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1

    except EmbeddingError:
        print("error: embedding provider failed", file=sys.stderr)
        return 2

    except RetrievalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    except psycopg.Error:
        print("error: database operation failed", file=sys.stderr)
        return 2

    finally:
        if conn is not None:
            conn.close()

    if args.json:
        print(json.dumps(
            dataclasses.asdict(result),
            default=str,
            indent=2,
            allow_nan=False,
        ))
        return 0

    stats = result.stats

    print(f"[{stats.mode}] {len(result.hits)} hits")

    if stats.reranked:
        print(f"Reranker: {stats.model}")
        print(
            f"Pool: {stats.pool_received}/{stats.pool_requested}, "
            f"scored: {stats.scored}, moved: {stats.moved}"
        )
        print(f"Model initialization: {stats.model_init_ms:.2f} ms")
        print(f"Scoring: {stats.scoring_ms:.2f} ms")
        print(f"Reranking: {stats.rerank_ms:.2f} ms")
    else:
        print("Reranking disabled")

    print(f"Retrieval: {stats.retrieval_ms:.2f} ms")
    print(f"Total: {stats.total_ms:.2f} ms")

    for hit in result.hits:
        score = (
            f" rerank={hit.rerank_score:.4f}"
            if hit.rerank_score is not None
            else ""
        )

        print(
            f"{hit.rank:>2}. {hit.filename} "
            f"chunk#{hit.chunk.ordinal} "
            f"original_rank={hit.hybrid_rank} "
            f"delta={hit.rank_delta:+d} "
            f"retrieval_score={hit.hybrid_score:.4f}"
            f"{score}"
        )

        print(f"    {' '.join(hit.chunk.content.split())[:140]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
