# Day 8 — Hybrid Retrieval

Blueprint Day 9: PostgreSQL full-text search and Reciprocal Rank Fusion.

## Scope

Day 8 extends Day 7 vector retrieval with lexical search, hybrid ranking,
retrieval quality evaluation, and read-only command-line tooling.

No database migration, Node.js API change, or new runtime dependency is
required. The existing Day 7 retrieval implementation remains available.

## Architecture

Question
  -> Validate request and resolve workspace index recipe
  -> Vector retrieval and/or PostgreSQL full-text search
  -> Reciprocal Rank Fusion for hybrid mode
  -> Ranked chunks with source attribution and retrieval diagnostics

Supported modes:

- `vector`: existing cosine-distance vector retrieval.
- `fts`: PostgreSQL full-text search without an embedding provider.
- `hybrid`: vector and lexical rankings combined through RRF.

## PostgreSQL full-text search

The existing generated `chunks.fts` tsvector column and GIN index are
reused. Strict matching uses `websearch_to_tsquery('english', ...)`
and cover-density ranking through `ts_rank_cd`, normalized with flag 32.

This ranking algorithm is not BM25.

When a plain question produces insufficient strict results, an optional
relaxed OR query searches normalized lexemes. Relaxed matches must
contain at least 40% of distinct query lexemes, rounded up, with a
minimum of one.

Strict hits always precede relaxed hits. Existing strict hits are
excluded from the relaxed result set to prevent duplicates.

Already-normalized lexemes are parsed as tsquery values without
applying English stemming a second time.

Explicit phrases, exclusions, and OR operators disable relaxation
on the lexical side. These operators are not global Boolean filters
over the vector results in hybrid mode.

All SQL user input is parameterized. Invalid input, including NUL
characters, oversized questions, invalid limits, and non-positive
statement timeouts, is rejected.

## Reciprocal Rank Fusion

RRF combines ranked lists without directly comparing their scores:

    RRF(chunk) = sum(weight / (k + rank))

Ranks are one-based. The default RRF constant is 60 and both source
weights default to 1.

Duplicate items contribute once per ranking. Zero-weight rankings
do not contribute candidates or affect fusion. Negative, NaN,
infinite, and all-zero weight configurations are rejected.

Ties are resolved by best source rank, followed by stable chunk key
ordering.

Hybrid mode still executes both retrieval sources, even if one has
zero ranking weight. Its diagnostics can therefore describe both.

## Hybrid retrieval contract

Default parameters:

- Mode: hybrid
- Top-K: 5
- Candidates per source: 50
- Maximum Top-K and candidates: 200
- Maximum question length: 8000 characters
- SQL statement timeout: 5000 ms

Effective candidate depth is max(candidates, top_k).

Results contain the final rank, chunk and document identifiers,
filename, content, character/page offsets, final score, source
ranks, vector distance, lexical score, and lexical match type.

Scores are mode-specific and should not be compared directly
across vector, FTS, and hybrid modes.

## Isolation and error handling

Retrieval uses tenant-scoped database transactions, PostgreSQL RLS,
explicit workspace and recipe filtering, and soft-deleted document
exclusion.

Tests verify isolation between both different workspaces and
different index recipes inside the same workspace.

An embedding model mismatch or unavailable embedding provider
causes vector/hybrid retrieval to fail explicitly. There is no
silent fallback to FTS. An empty lexical result list is valid and
can be fused with vector results.

The read-only CLI reports user-safe retrieval and embedding errors,
redacts raw database errors, and closes connections after use.

Workspace identifiers are internal retrieval scope parameters,
not an authentication mechanism. Authenticated HTTP retrieval
remains deferred.

## Retrieval evaluation

The evaluation module measures:

- Hit@1: proportion of questions with a relevant document ranked first.
- Hit@K: proportion with a relevant document among the top K chunks.
- MRR@K: mean reciprocal rank of the first relevant result within K.
- Mean elapsed retrieval time.

Missing relevant results contribute zero to MRR@K.

Relevance can be labelled using filenames or stable document UUIDs.
UUIDs are preferred because filenames may not be unique.

See `docs/hybrid_cases.example.json` for the dataset format.

## Command-line usage

Run from `apps/ai` with the existing worker environment configured.

Hybrid search:

    .venv/bin/python -m evalrag_ai.retrieval.hybrid_cli search \
      --workspace YOUR_WORKSPACE_UUID \
      --mode hybrid -k 5 --candidates 50 "refund policy"

Keyword-only search:

    .venv/bin/python -m evalrag_ai.retrieval.hybrid_cli search \
      --workspace YOUR_WORKSPACE_UUID \
      --mode fts "payment gateway"

Evaluation:

    .venv/bin/python scripts/hybrid_check.py \
      --workspace YOUR_WORKSPACE_UUID \
      --cases my_cases.json \
      -k 3 --candidates 50

For machine-readable output, add `--json`.
To evaluate only keyword search, add `--modes fts`.

The new CLI defaults to hybrid mode. The existing Day 7 vector
retrieval CLI remains unchanged.

## Five-question synthetic benchmark

The acceptance fixture ingests 17 short documents through the
worker and evaluates five hand-written questions.

Local results on 2026-12-25:

| Mode | Hit@1 | Hit@3 | MRR@3 | Mean latency |
|---|---:|---:|---:|---:|
| Vector | 0.800 | 1.000 | 0.867 | 18.54 ms |
| FTS | 0.600 | 0.600 | 0.600 | 15.68 ms |
| Hybrid | 1.000 | 1.000 | 1.000 | 26.07 ms |

First relevant ranks:

- Vector: [1, 1, 3, 1, 1]
- FTS: [None, None, 1, 1, 1]
- Hybrid: [1, 1, 1, 1, 1]

The fixture uses a simulated semantic embedding provider, not
Gemini. These results validate complementary retrieval signals
and fusion behavior on the constructed dataset.

They do not establish production retrieval quality or latency.

## Local verification

Python 3.14.4, PostgreSQL 16 with pgvector, and the existing local
Assay infrastructure:

- 163 existing non-chaos tests at the Day 7 baseline.
- 146 additional Day 8 tests.
- 309 non-chaos tests passed.
- 4 chaos tests passed separately.
- 313 total passing tests.
- Full non-chaos suite completed in 180.02 seconds.
- Chaos suite completed in 25.58 seconds.

Run:

    cd apps/ai
    .venv/bin/python -m pytest -q -m "not chaos" --tb=short
    .venv/bin/python -m pytest -m chaos tests/chaos -q --tb=short

Stop the background Docker worker before running integration tests
so it cannot compete with test workers.

## Limitations and future work

- Real Gemini retrieval quality has not been independently verified.
- The benchmark is small, synthetic, and designed around complementary
  lexical and vector failure cases.
- GIN index existence is verified; index selection and large-scale
  query performance depend on the PostgreSQL planner and corpus.
- The SQL timeout is per statement, not an end-to-end request deadline.
- Vector and lexical searches do not share a single consistent snapshot.
  Concurrent deletion or reindexing may affect their agreement.
- English FTS configuration is fixed by the existing schema.
- Filename-based relevance labels can be ambiguous; prefer UUIDs.
- No cross-encoder reranking, query rewriting, or authenticated
  HTTP retrieval is included in this milestone.

Next milestone: candidate reranking and reranking evaluation.
