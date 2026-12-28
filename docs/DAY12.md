# Day 12 — Semantic Verification and Bounded Regeneration

Blueprint Day 13.

## Objective

Prevent unsupported generated answers from being published by
introducing semantic verification, bounded regeneration, fail-closed
refusal and durable execution telemetry.

## Execution flow

classify -> rewrite -> retrieve -> grade -> generate -> verify

If verification succeeds, finalize the answer.

If verification fails, regenerate within the configured cumulative
call budget or refuse the answer.

Verification requires explicit agentic mode and is disabled by default.
Existing Day 10 and Day 11 streaming behavior remains unchanged.

## Grounding safeguards

- Buffer generated drafts until verification completes.
- Validate citation references against retrieved evidence.
- Check individual factual units for semantic support.
- Reject unsupported and contradictory claims.
- Apply server-side lexical and numerical consistency safeguards.
- Restrict non-factual exemptions to explicitly permitted framing.
- Revalidate evidence after judging and before final publication.
- Never publish an unverified draft as a successful grounded answer.
- Refuse unsupported answers when regeneration is exhausted.

## Regeneration and budgets

- One regeneration by default, with a hard maximum of two.
- Generation and verification consume the cumulative LLM call budget.
- Preserve bounded retrieval retries.
- Record individual logical model calls and repair attempts.
- Reconcile persisted token totals against individual call records.
- Preserve completed call accounting across cancellation.

## Verification model

JUDGE_MODEL optionally selects the judge model.

When unset, the judge uses the configured utility or generation model.

Live acceptance was performed with gemini-3.1-flash-lite.

## Persistence and telemetry

- Persist grounded status, regeneration count and retrieval retries.
- Record completed execution steps in run_steps.
- Restrict telemetry metadata to approved counters and enumerations.
- Reject conflicting duplicate step records.
- Maintain tenant-scoped PostgreSQL transactions.
- Keep external model calls outside database transactions.
- Finalize run and call records atomically.
- Preserve compatibility with the legacy generation call interface.

Telemetry writes are best effort. Completed steps can survive process
termination, but abrupt process death can leave a run marked running.

## LangGraph orchestration

The plain Python driver and LangGraph implementation share a transition
table and execution semantics.

Verification mode emits step events and an authoritative terminal result,
rather than streaming unverified draft tokens.

Cancellation, backpressure and disabled external tracing are covered
by regression tests.

## Verified results

Local environment:
- Python 3.14.4
- PostgreSQL with pgvector
- LangGraph 1.3.6
- LangSmith 0.18.3

Results:
- Regular suite: 1207 passed, 4 deselected.
- Worker chaos suite: 4 passed.
- Optional LangGraph suite: 43 passed.
- Live Gemini: all three acceptance scenarios passed across two runs.
- New regular tests since Day 11: 182.

The first live Python acceptance attempt encountered an LLM timeout.
The isolated rerun passed without weakening assertions.

Both live execution drivers returned the correct refund policy with
valid citations, grounded=true and zero regenerations.

The unsupported question was refused.

The upstream implementation pack reported 21 successful mutation
checks. These mutation checks were not independently rerun locally.

## Limitations

- Semantic verification is not a mathematical guarantee of truth.
- The judge can make incorrect relevance or support decisions.
- Numerical and lexical safeguards are conservative heuristics.
- English-centric checks may reject valid multilingual answers.
- Evidence revalidation does not provide an atomic snapshot across
  the entire external model execution.
- Verification adds latency and additional model calls.
- Live acceptance uses a small controlled corpus, not a statistically
  representative evaluation dataset.
- Hard process termination requires future run reconciliation.

## Scope

No new database migration, HTTP endpoint or base runtime dependency.

The next milestone will follow the project blueprint.
