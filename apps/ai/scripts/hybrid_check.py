"""Evaluate retrieval modes against a labelled question dataset."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from uuid import UUID

import psycopg

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.db.tenant import connect
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.retrieval.errors import RetrievalError
from evalrag_ai.retrieval.hybrid import MODES, HybridRetriever
from evalrag_ai.retrieval.hybrid_eval import evaluate, load_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--workspace", required=True, type=UUID)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--config", type=UUID)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=50)

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
    )

    parser.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
        settings = load_settings()

        needs_embedder = any(
            mode in ("vector", "hybrid")
            for mode in args.modes
        )

        embedder = (
            build_embedding_provider(settings)
            if needs_embedder
            else None
        )

        conn = connect(
            settings.database_url_worker.get_secret_value()
        )

    except (OSError, ValueError, SettingsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    except psycopg.Error:
        print(
            "error: could not connect to the retrieval database.",
            file=sys.stderr,
        )
        return 2

    try:
        scores = evaluate(
            HybridRetriever(conn, embedder),
            args.workspace,
            cases,
            index_config_id=args.config,
            k=args.k,
            candidates=args.candidates,
            modes=args.modes,
        )

    except (RetrievalError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    except psycopg.Error:
        print("error: database query failed.", file=sys.stderr)
        return 2

    finally:
        conn.close()

    if args.json:
        print(json.dumps({
            "case_count": len(cases),
            "k": args.k,
            "candidates": args.candidates,
            "effective_candidates": max(args.k, args.candidates),
            "scores": {
                mode: dataclasses.asdict(score)
                for mode, score in scores.items()
            },
        }, indent=2, allow_nan=False))

        return 0

    print(
        f"{len(cases)} questions, "
        f"k={args.k}, "
        f"candidates={max(args.k, args.candidates)}"
    )

    print(
        f"{'mode':<8}"
        f"{'hit@1':>8}"
        f"{f'hit@{args.k}':>9}"
        f"{f'MRR@{args.k}':>9}"
        f"{'mean ms':>10}   ranks"
    )

    for score in scores.values():
        ranks = " ".join(
            str(rank) if rank is not None else "-"
            for rank in score.ranks
        )

        print(
            f"{score.mode:<8}"
            f"{score.hit_at_1:>8.3f}"
            f"{score.hit_at_k:>9.3f}"
            f"{score.mrr:>9.3f}"
            f"{score.mean_elapsed_ms:>10.2f}   "
            f"{ranks}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
