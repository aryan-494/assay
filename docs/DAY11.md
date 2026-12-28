# Day 11 — Agentic Retrieval

Blueprint Day 12: classify, rewrite, retrieve, grade and bounded retry.

## Architecture

    Classify
      -> Rewrite
      -> Retrieve
      -> Grade
      -> Retry or Generate
      -> Finalize

Python and LangGraph share the same nodes and conditional routing table.

Agentic mode is opt-in. Existing Day 10 behavior remains the default.

## Capabilities

- Strict structured JSON output validation.
- Classification into in_scope, chitchat and unsafe.
- Query rewriting with normalized query deduplication.
- Multi-query hybrid retrieval and reciprocal rank fusion.
- Relevance grading against the original question.
- Bounded retrieval retries and structured-output repairs.
- Evidence verification before grading and generation.
- Optional validated conversation history.
- Optional separate utility model.
- Atomic persistence of generation and utility calls.
- Accurate retrieval retry counts and token totals.
- Safe cancellation, deadlines and fail-closed provider handling.

## Default limits

| Setting | Default |
| --- | --- |
| Retrieval retries | 2 |
| Retrieval rounds | 3 maximum |
| Queries per round | 4 |
| Unique queries per run | 8 |
| Grading pool | 10 |
| Graded candidates per run | 20 |
| Required relevant passages | 1 |
| Grader passage characters | 1500 |
| Serialized grader context characters | 12000 |
| Logical LLM calls | 12 |
| Structured-output repairs | 3 |

Generation capacity is reserved within the logical call budget.

No generation occurs with zero relevant passages.

If some relevant passages exist but the configured minimum is not
reached and retries are exhausted, generation may use those passages.

## Reliability improvements

The implementation was hardened during local integration:

- Generation usage no longer duplicates aggregate utility usage.
- Rewrite failures route directly to finalization in LangGraph.
- Deadlines are checked after utility stream completion.
- Utility streams are closed without duplicate cleanup.
- Truncated structured output can receive one bounded repair.
- Grading limits include serialized passage overhead.
- Oversized first passages are safely truncated.
- Actual retry counts are persisted in query_runs.
- LLM call records follow execution order.
- Invalid retry counters and inconsistent settings are rejected.
- Unicode formatting and control characters are rejected where required.

## Security

- Workspace-scoped retrieval and database evidence verification.
- Retrieved passages and history are treated as untrusted input.
- Utility models have no tools or side effects.
- Provider failures never silently bypass grading.
- No external LangSmith tracing.
- No credentials or raw provider responses in error messages.
- Utility output is not streamed to clients.

These controls reduce risk but do not guarantee resistance to
prompt injection or prove semantic grounding.

## Verified results

Environment: Python 3.14.4, PostgreSQL and LangGraph 1.3.6.

- Regular suite: 1025 passed, 4 deselected.
- Chaos suite: 4 passed.
- Optional real LangGraph suite: 24 passed.
- Day 10 regression suite remains passing.

Real Gemini model: gemini-3.1-flash-lite.

Both Python and LangGraph produced the expected refund answer,
with a citation to refunds.txt.

    Retrieval rounds: 1
    Unique queries: 4
    Graded passages: 4
    Relevant passages: 1
    Logical LLM calls: 4
    Repair calls: 0

Chitchat routing and unrelated-question refusal also passed.

One initial LangGraph live request timed out. The isolated rerun
passed without changing timeouts. The underlying cause is unconfirmed.

These are synthetic acceptance checks, not a general quality benchmark.

## Limitations

- Grading measures relevance, not factual support for every claim.
- Semantic verification and regeneration remain future work.
- Model relevance decisions and latency can vary.
- Model prices remain unknown rather than estimated.
- No HTTP endpoint, frontend change or database migration.
- No retrieval-quality improvement is claimed without a benchmark.

## Next milestone

Blueprint Day 13: answer verification, bounded regeneration,
grounding-based refusal and durable execution-step telemetry.
