"""Read-only search from the command line.

    python -m evalrag_ai.retrieval.cli search --workspace <uuid> [--config <uuid>] [-k 5] [--strategy auto] [--json] "your question"

Uses the same environment as the worker (DATABASE_URL_WORKER, EMBEDDING_PROVIDER, EMBEDDING_MODEL, GEMINI_API_KEY, ...).
It only reads. The embedder must match the index recipe, otherwise it refuses to search.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from uuid import UUID

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.core.logging import setup_logging
from evalrag_ai.db.tenant import connect
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.retrieval.errors import RetrievalError
from evalrag_ai.retrieval.retriever import VectorRetriever


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalrag_ai.retrieval.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="vector search one question")
    s.add_argument("question")
    s.add_argument("--workspace", required=True, type=UUID)
    s.add_argument("--config", type=UUID, default=None, help="index recipe id (default: the workspace's default recipe)")
    s.add_argument("-k", "--top-k", type=int, default=5)
    s.add_argument("--strategy", choices=["auto", "exact", "ann"], default="auto")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))
    try:
        settings = load_settings()
        embedder = build_embedding_provider(settings)
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    conn = connect(settings.database_url_worker.get_secret_value())
    try:
        res = VectorRetriever(conn, embedder).retrieve(args.workspace, args.question, index_config_id=args.config, top_k=args.top_k, strategy=args.strategy)
    except RetrievalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        conn.close()

    if args.json:
        print(json.dumps({"stats": dataclasses.asdict(res.stats), "hits": [{**dataclasses.asdict(h), "score": h.score} for h in res.hits]}, default=str, indent=2))
        return 0
    st = res.stats
    print(f"[{st.strategy} / {st.reason}] {len(res.hits)} hits in {st.elapsed_ms} ms (pgvector {st.pgvector_version}, ef_search={st.ef_search})")
    for h in res.hits:
        page = f" p.{h.page_start}" if h.page_start else ""
        snippet = " ".join(h.content.split())[:160]
        print(f"{h.rank:>2}. score={h.score:.3f} {h.filename}{page} chunk#{h.ordinal} [{h.char_start}:{h.char_end}]\n    {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
