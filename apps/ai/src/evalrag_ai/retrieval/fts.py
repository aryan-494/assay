"""Tenant-scoped keyword search over `chunks.fts` (PostgreSQL full-text search, 'english' configuration, GIN index).

`ts_rank_cd` is NOT BM25 (it scores cover density of the matched terms and ignores corpus-wide term rarity); say so when you
describe the project. Matching is exact (no approximation), so unlike HNSW there is no recall problem under a tenant filter.

Two passes, strict first:
  strict   `websearch_to_tsquery`: every word must be present (supports "quoted phrases", `-excluded` and `or`).
  relaxed  the same words joined with OR. Natural-language questions rarely contain only words that occur in one chunk, so
           the strict pass often finds nothing. Relaxed matches are appended AFTER the strict ones, never above them, and a chunk
           must contain at least `min_terms_for(n)` of the question's n distinct words (a single shared word such as "get" is
           not evidence; without this rule such chunks pushed correct answers down in fused rankings, see docs/DAY8.md).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.errors import InvalidQuery, SearchTimeout

MAX_QUERY_CHARS = 8_000
MAX_LIMIT = 200


def min_terms_for(n_terms: int) -> int:
    """How many of the question's distinct words a relaxed match must contain: 1 for up to 2 words, else 40% (rounded up)."""
    return 1 if n_terms <= 2 else -(-n_terms * 2 // 5)

_EXPLICIT_OPERATORS = re.compile(
    r'"|\bor\b|(?<!\w)-(?=\S)',
    re.IGNORECASE,
)

def allows_relaxed_matching(text: str, parsed_query: str) -> bool:
    """Do not relax explicit phrase, exclusion or OR semantics."""
    return not (
        _EXPLICIT_OPERATORS.search(text)
        or "!" in parsed_query
        or "|" in parsed_query
    )

_LEXEMES = """
SELECT cardinality(tsvector_to_array(to_tsvector('english', %(text)s))) AS n,
       websearch_to_tsquery('english', %(text)s)::text AS parsed
"""

_COLUMNS = "c.id AS chunk_id, c.document_id, d.filename, c.ordinal, c.content, c.char_start, c.char_end, c.page_start, c.page_end"

_STRICT = f"""
SELECT {_COLUMNS}, ts_rank_cd(c.fts, websearch_to_tsquery('english', %(text)s), 32) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id AND d.workspace_id = c.workspace_id
WHERE c.workspace_id = %(ws)s AND c.index_config_id = %(cfg)s AND d.deleted_at IS NULL
  AND numnode(websearch_to_tsquery('english', %(text)s)) > 0 AND c.fts @@ websearch_to_tsquery('english', %(text)s)
ORDER BY score DESC, c.id
LIMIT %(limit)s
"""
# The tsquery is written inline (not in a subselect) so the planner sees a constant and can use the GIN index.
# plainto_tsquery yields  'word1' & 'word2'  with every lexeme quoted by PostgreSQL itself; swapping the operators gives an OR query
# without ever putting user text into SQL or into a hand-written tsquery.
_RELAXED = f"""
SELECT {_COLUMNS}, ts_rank_cd(c.fts, (replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')::tsquery), 32) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id AND d.workspace_id = c.workspace_id
WHERE c.workspace_id = %(ws)s AND c.index_config_id = %(cfg)s AND d.deleted_at IS NULL
  AND numnode((replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')::tsquery)) > 0 AND c.fts @@ (replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')::tsquery) AND c.id <> ALL(%(skip)s::uuid[])
  AND cardinality(ARRAY(SELECT unnest(tsvector_to_array(c.fts)) INTERSECT SELECT unnest(tsvector_to_array(to_tsvector('english', %(text)s)))))
      >= %(min_terms)s
ORDER BY score DESC, c.id
LIMIT %(limit)s
"""


@dataclass(frozen=True, slots=True)
class FtsHit:
    rank: int  # 1 = best
    chunk_id: UUID
    document_id: UUID
    filename: str
    ordinal: int
    content: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    score: float  # ts_rank_cd normalised to 0..1 (rank / (rank + 1)); only meaningful for ordering within one query
    match: str  # 'strict' | 'relaxed'


@dataclass(frozen=True, slots=True)
class FtsStats:
    mode: str  # 'strict' | 'strict+relaxed' | 'relaxed' | 'empty'
    strict_rows: int
    relaxed_rows: int
    elapsed_ms: float


def _run(conn, ws, sql, params, timeout_ms) -> list[dict]:
    try:
        with tenant_tx(conn, ws):
            conn.execute("SELECT set_config('statement_timeout', %s, true), set_config('jit', 'off', true)", (str(int(timeout_ms)),))
            return conn.execute(sql, params).fetchall()
    except pg_errors.QueryCanceled:
        raise SearchTimeout(f"The keyword search took longer than {timeout_ms} ms and was cancelled.") from None


def fts_search(
    conn: psycopg.Connection, *, workspace_id: UUID, index_config_id: UUID, query: str, limit: int = 50, relaxed: bool = True, timeout_ms: int = 5_000,
) -> tuple[list[FtsHit], FtsStats]:
    if not isinstance(query, str):
        raise InvalidQuery("The query must be text.")
    if "\x00" in query:
        raise InvalidQuery("The query contains a NUL character.")
    text = query.strip()
    if not text:
        raise InvalidQuery("The query is empty.")
    if len(text) > MAX_QUERY_CHARS:
        raise InvalidQuery(f"The query is longer than {MAX_QUERY_CHARS} characters.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise InvalidQuery(f"limit must be between 1 and {MAX_LIMIT}.")
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 1:
        raise InvalidQuery("timeout_ms must be a positive integer.")
    started = time.perf_counter()
    base = {"text": text, "ws": workspace_id, "cfg": index_config_id, "limit": limit}
    strict = _run(conn, workspace_id, _STRICT, base, timeout_ms)
    extra: list[dict] = []
    if relaxed and len(strict) < limit and allows_relaxed_matching(text, ""):
        query_info = _run(conn, workspace_id, _LEXEMES, base, timeout_ms)[0]
        n_terms = query_info["n"]
        if n_terms and allows_relaxed_matching(text, query_info["parsed"]):
            extra = _run(conn, workspace_id, _RELAXED, {**base, "limit": limit - len(strict), "skip": [r["chunk_id"] for r in strict], "min_terms": min_terms_for(n_terms)}, timeout_ms)
    rows = [(r, "strict") for r in strict] + [(r, "relaxed") for r in extra]
    hits = [
        FtsHit(i, r["chunk_id"], r["document_id"], r["filename"], r["ordinal"], r["content"], r["char_start"], r["char_end"], r["page_start"], r["page_end"],
               float(r["score"]), kind)
        for i, (r, kind) in enumerate(rows, start=1)
    ]
    mode = "empty" if not rows else "strict" if not extra else "relaxed" if not strict else "strict+relaxed"
    return hits, FtsStats(mode, len(strict), len(extra), round((time.perf_counter() - started) * 1000, 2))
