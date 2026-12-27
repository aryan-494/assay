# Day 10 — Streamed cited answer generation

Blueprint Day 11: retrieve, generate, citations, streaming.

## Implementation

- Gemini streaming provider with typed, redacted errors.
- Vector, FTS, hybrid and optional cross-encoder retrieval.
- Database-backed verification of retrieved evidence.
- Versioned generation prompt and bounded JSON context.
- Streaming structural citation validation.
- Deterministic refusal when usable evidence is absent.
- Atomic query-run and generation-call persistence.
- Optional LangGraph orchestration.
- Local answer-generation CLI.

No schema migration, API application change, HTTP endpoint, or
mandatory runtime dependency was introduced.

## Execution lifecycle

1. Validate input and resolve the workspace index recipe.
2. Persist a running query run.
3. Retrieve and verify workspace-scoped evidence.
4. Construct numbered, bounded context.
5. Stream the model response through citation validation.
6. Produce an authoritative answer, refusal, or error.
7. Persist terminal status and generation usage atomically.

Plain Python and LangGraph share the same execution nodes.
LangGraph is optional, uses no checkpoint store, and explicitly
disables external LangSmith tracing.

## Safety and reliability

- Explicit tenant and recipe filters alongside PostgreSQL RLS.
- Reject forged, deleted, missing, and cross-tenant evidence.
- Treat document content as untrusted data.
- No model tools or model-controlled side effects.
- Bounded context, output, retries, and provider deadlines.
- No database transaction during generation.
- Cooperative cancellation and graph event backpressure.
- Workspace-namespaced request IDs prevent duplicate starts.

Streamed tokens are provisional. Consumers must replace them with
the final answer or refusal, and discard them on error.

Citations refer only to passages actually supplied to the model.
Snippets come from those passages, not generated text.

Structural citation validity does not establish factual entailment.
The grounded field remains NULL until semantic verification is added.

## Persistence

Terminal query-run updates and generation-call insertion are atomic.
Unknown token usage is distinguished through metadata.
Unknown prices are recorded with price_known=false, not assumed
to represent free generation.

Request IDs reject duplicates rather than replay previous answers.

## Verified local results

Environment: Python 3.14.4, PostgreSQL 16, pgvector, SeaweedFS.

| Suite | Result |
| --- | --- |
| Day 9 regular baseline | 473 passed |
| New Day 10 automated tests | 354 passed |
| Full regular regression | 827 passed |
| Worker chaos recovery | 4 passed |
| Optional real LangGraph tests | 8 passed |
| Real Gemini acceptance | 2 passed |

Regular regression duration: 262.60 seconds.
Chaos tests duration: 24.34 seconds.

Optional dependencies verified:

- langgraph==1.3.6
- langsmith==0.18.3

## Real Gemini benchmark

Model: gemini-3.1-flash-lite.

Direct streaming smoke test: 39 input tokens, 16 output tokens,
1431.49 ms total latency.

Integrated tests used real FTS, PostgreSQL, Gemini, and a synthetic
refund question.

| Metric | Python | LangGraph |
| --- | ---: | ---: |
| Retrieval ms | 22.15 | 20.36 |
| First token ms | 949.28 | 1023.35 |
| Generation ms | 1061.59 | 1107.00 |
| Total pipeline ms | 1102.26 | 1163.47 |
| Input tokens | 274 | 274 |
| Output tokens | 26 | 26 |

Both produced the expected refund answer with a citation to
refunds.txt and successfully persisted the run.

gemini-2.5-flash-lite appeared in model discovery but returned
HTTP 404 on the tested account. gemini-3.1-flash-lite succeeded.

These are individual smoke-test measurements, not representative
production performance or general factual-accuracy benchmarks.

## Limitations

- Structural citations are not semantic verification.
- Prompt injection defenses cannot guarantee immunity.
- External generation sends selected evidence to Gemini.
- Persistent database outages or abrupt process termination may
  leave running records requiring reconciliation.
- Synchronous retrieval and local inference are not forcibly
  preemptible.
- The CLI assumes a trusted operator; RLS does not replace
  application authentication and authorization.

Classification, rewriting, grading, semantic verification,
durable step traces, HTTP streaming and chat UI remain later work.
