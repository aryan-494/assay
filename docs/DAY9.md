# Day 9 — Cross-encoder reranking

Blueprint milestone: Day 10.

## Objective

Improve retrieval ranking by applying a local cross-encoder to
a wider candidate pool before returning the final top-k results.

## Architecture

    Question
        |
        v
    Vector / FTS / Hybrid retrieval
        |
        v
    Candidate pool
        |
        v
    Optional cross-encoder scoring
        |
        v
    Stable descending relevance sort
        |
        v
    Final top-k

Day 8 retrieval remains unchanged. Reranking is implemented as
a separate wrapper and is disabled by default.

## Implemented modules

- `retrieval/rerank.py`: reranker protocol, validated scoring,
  candidate-pool management, ranking, statistics and paired comparison.
- `retrieval/cross_encoder.py`: lazy-loaded local cross-encoder adapter.
- `retrieval/rerank_eval.py`: paired quality and latency evaluation.
- `retrieval/rerank_cli.py`: opt-in read-only retrieval CLI.
- `scripts/rerank_check.py`: labelled benchmark CLI.

## Candidate-pool semantics

The default reranking pool is 50, with a maximum of 200 candidates.

When reranking is enabled, the effective pool is at least top_k.
All available candidates in that pool are scored before truncation.

Reranking cannot recover documents that are absent from the
candidate pool.

When reranking is disabled, the wrapper makes the ordinary
Day 8 retrieval call without loading a reranker.

## Ranking semantics

Results are sorted by descending cross-encoder relevance score.
Equal scores preserve the original retrieval order.

Each result retains its original chunk, retrieval score,
original rank, reranking score and rank delta.

Rank delta is calculated as:

    original rank - final rank

Positive values indicate promotion.

Cross-encoder scores are relevance scores, not calibrated
probabilities. They must not be compared directly with cosine
similarity or RRF scores.

## Model

- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Verified revision: `233902d25c440f23af6f7d6e94d2946bac0bee0a`
- Architecture: lightweight MiniLM cross-encoder
- Execution: local CPU inference
- Verified PyTorch: `2.16.0+cpu`
- Verified Sentence Transformers: `6.3.0`
- Verified Python: `3.14.4`

Sentence Transformers is an optional dependency.
The base worker installation does not require PyTorch.

## Reliability and isolation

- Reranking is explicitly opt-in.
- Lazy model loading avoids initialization during ordinary retrieval.
- Model loading and prediction are protected against concurrent access.
- Remote model code is not trusted.
- Cached model loading is supported.
- Scoring executes outside database transactions.
- Existing RLS, workspace and recipe restrictions remain in effect.
- Deleted documents are excluded before scoring.
- Invalid scores, NaN, infinity and incorrect score counts are rejected.
- Scoring failures raise an error without silent fallback.
- Empty result sets do not initialize or execute the model.
- Passage text passed for scoring is capped at 2,000 characters by default.
- Model input is limited to 512 tokens by default.
- Returned source chunks are not truncated by the scoring cap.

## Evaluation methodology

Baseline and reranked arms use the same retrieved candidate pool.

The baseline is the original ordering of that pool, truncated to
the evaluation top-k. The reranked arm scores the whole pool before
truncation.

This avoids confounding the comparison with separate retrieval calls.

If the evaluation pool expands the retrieval candidate depth, the
paired baseline may differ from a standalone retrieval at a smaller
candidate depth.

Supported metrics:

- Hit@1
- Hit@k
- MRR@k
- Mean retrieval latency
- Mean scoring latency
- Mean reranking latency
- Total model initialization time
- Per-question relevant ranks

Relevance labels support document UUIDs and filenames.
Document UUIDs are recommended when filenames are ambiguous.

## Local validation results

Environment: WSL, PostgreSQL 16, pgvector 1.0.0,
SeaweedFS, Python 3.14.4 and CPU-only PyTorch.

### Simulated overlap benchmark

Five labelled questions, simulated vector embeddings and
simulated lexical-overlap reranker.

| Arm | Hit@1 | Hit@3 | MRR@3 |
|---|---:|---:|---:|
| Baseline | 1.000 | 1.000 | 1.000 |
| Reranked | 1.000 | 1.000 | 1.000 |

The simulated oracle benchmark also verified that a relevant
document outside the initial top-k can be promoted to rank one.

Neither simulated benchmark establishes real model quality.

### Real cross-encoder smoke test

The actual pinned model loaded successfully using CPU inference.

Question: How long do I have to request a refund?

| Passage | Cross-encoder score |
|---|---:|
| Refund within 30 days | 8.695535 |
| Payment gateway timeout | -10.082322 |
| Single sign-on | -11.284798 |

The refund passage was correctly ranked first.

| Measurement | Observed latency |
|---|---:|
| Initial download and model initialization | 48569.99 ms |
| First inference, three passages | 131.73 ms |
| Repeated inference, three passages | 82.75 ms |
| Repeated initialization on loaded adapter | 0.00 ms |
| Cached offline initialization in separate process | 9879.41 ms |

Offline model loading and scoring also passed.

### Real cross-encoder paired retrieval benchmark

Actual PostgreSQL retrieval, actual cross-encoder inference,
simulated vector embeddings and five synthetic labelled questions.

Pool: 50. Evaluation top-k: 3.

| Arm | Hit@1 | Hit@3 | MRR@3 | Relevant ranks |
|---|---:|---:|---:|---|
| Baseline | 0.800 | 1.000 | 0.900 | 1, 1, 2, 1, 1 |
| Reranked | 1.000 | 1.000 | 1.000 | 1, 1, 1, 1, 1 |

| Measurement | Observed latency |
|---|---:|
| Mean baseline end-to-end | 47.60 ms |
| Mean shared retrieval | 47.56 ms |
| Mean cross-encoder scoring | 630.52 ms |
| Mean reranking stage including initialization | 3531.93 ms |
| Total cached model initialization | 14506.53 ms |
| Mean reranked end-to-end including initialization | 3579.55 ms |

The model initialization occurred during the first question only.

These timings describe one local CPU run, not a throughput
guarantee or production latency SLA.

The result demonstrates genuine cross-encoder reranking on the
small test corpus. It does not establish general improvement
on production documents or real Gemini embeddings.

## Test results

- Previous non-chaos baseline: 309 passed.
- New automated Day 9 tests: 164.
- Full non-chaos regression: 473 passed.
- Chaos tests: 4 passed.
- Total automated tests: 477 passed.
- Manual real-model acceptance benchmark: 1 passed.

The manual benchmark is excluded from automatic test collection
and requires explicit opt-in.

## Out of scope

- HTTP retrieval endpoint
- Database migrations
- API service modifications
- Query rewriting
- Agents
- GPU serving
- Production-scale quality and latency benchmarking

See `RERANKING.md` for installation and operational instructions.
