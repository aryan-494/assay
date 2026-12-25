"""Read-only search from the command line in any mode (vector, fts or hybrid). Day 7's `cli` module is unchanged.

    python -m evalrag_ai.retrieval.hybrid_cli search --workspace <uuid> [--config <uuid>] [--mode hybrid] [-k 5] [--candidates 50] [--json] "question"

Same environment as the worker. `--mode fts` needs no embedding provider to be reachable.
"""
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
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.retrieval.errors import RetrievalError
from evalrag_ai.retrieval.hybrid import HybridRetriever


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalrag_ai.retrieval.hybrid_cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="search one question")
    s.add_argument("question")
    s.add_argument("--workspace", required=True, type=UUID)
    s.add_argument("--config", type=UUID, default=None, help="index recipe id (default: the workspace's default recipe)")
    s.add_argument("--mode", choices=["vector", "fts", "hybrid"], default="hybrid")
    s.add_argument("-k", "--top-k", type=int, default=5)
    s.add_argument("--candidates", type=int, default=50, help="how many results each search contributes before fusion")
    s.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))
    try:
        settings = load_settings()
        embedder = build_embedding_provider(settings) if args.mode != "fts" else None
        conn = connect(settings.database_url_worker.get_secret_value())
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    except psycopg.Error:
        print("error: could not connect to the retrieval database.", file=sys.stderr)
        return 1
    return _hybrid(conn, embedder, args)


def _hybrid(conn, embedder, args) -> int:
    try:
        res = HybridRetriever(conn, embedder).retrieve(
            args.workspace, args.question, mode=args.mode, top_k=args.top_k, candidates=args.candidates, index_config_id=args.config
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
        print(json.dumps(dataclasses.asdict(res), default=str, indent=2))
        return 0
    st = res.stats
    fts = f", keywords: {st.fts.mode}" if st.fts else ""
    print(f"[{st.mode}] {len(res.hits)} hits in {st.elapsed_ms} ms (vector candidates {st.vector_hits}, keyword candidates {st.fts_hits}, in both {st.overlap}{fts})")
    for h in res.hits:
        where = f"vec#{h.vector_rank}" if h.vector_rank else "vec -"
        where += f" fts#{h.fts_rank}({h.fts_match})" if h.fts_rank else " fts -"
        snippet = " ".join(h.content.split())[:140]
        print(f"{h.rank:>2}. score={h.score:.4f} {where}  {h.filename} chunk#{h.ordinal} [{h.char_start}:{h.char_end}]\n    {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
