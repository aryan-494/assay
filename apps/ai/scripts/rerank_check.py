"""Compare retrieval with and without cross-encoder reranking."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from uuid import UUID

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.core.logging import setup_logging
from evalrag_ai.db.tenant import connect
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.retrieval.cross_encoder import (
    DEFAULT_MODEL,
    CrossEncoderReranker,
)
from evalrag_ai.retrieval.errors import RetrievalError
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.hybrid_eval import load_cases
from evalrag_ai.retrieval.rerank import RerankingRetriever
from evalrag_ai.retrieval.rerank_eval import (
    evaluate_rerank,
    format_table,
)
from evalrag_ai.retrieval.vector import MAX_TOP_K


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--workspace", required=True, type=UUID)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--config", type=UUID)
    parser.add_argument(
        "--mode",
        choices=("vector", "fts", "hybrid"),
        default="hybrid",
    )
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--pool", type=int, default=50)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="load cross-encoder from local cache only",
    )
    parser.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if not all(
        1 <= value <= MAX_TOP_K
        for value in (args.k, args.pool, args.candidates)
    ):
        print(
            f"error: k, pool and candidates must be "
            f"between 1 and {MAX_TOP_K}",
            file=sys.stderr,
        )
        return 2

    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError):
        print(
            "error: could not load evaluation cases; "
            "check the file, JSON format and relevance labels",
            file=sys.stderr,
        )
        return 2

    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))

    conn = None

    try:
        settings = load_settings()

        embedder = (
            None
            if args.mode == "fts"
            else build_embedding_provider(settings)
        )

        reranker = CrossEncoderReranker(
            args.model,
            local_files_only=args.offline,
            revision=args.revision,
        )

        conn = connect(
            settings.database_url_worker.get_secret_value()
        )

        retriever = RerankingRetriever(
            HybridRetriever(conn, embedder),
            reranker,
            pool=args.pool,
        )

        scores = evaluate_rerank(
            retriever,
            args.workspace,
            cases,
            k=args.k,
            mode=args.mode,
            candidates=args.candidates,
            pool=args.pool,
            index_config_id=args.config,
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

    report = {
        "model": reranker.model_id,
        "revision": args.revision,
        "mode": args.mode,
        "case_count": len(cases),
        "k": args.k,
        "pool": args.pool,
        "candidates": args.candidates,
        "comparison": "shared_candidate_pool",
        "scores": {
            name: dataclasses.asdict(score)
            for name, score in scores.items()
        },
    }

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"Model: {report['model']}")
        print(f"Mode: {args.mode}")
        print(f"Questions: {len(cases)}")
        print(f"Top-k: {args.k}")
        print(f"Reranking pool: {args.pool}")
        print("Comparison: shared candidate pool")
        print("Model initialization is measured, not discarded.")
        print()
        print(format_table(scores, args.k))

    return 0


if __name__ == "__main__":
    sys.exit(main())
