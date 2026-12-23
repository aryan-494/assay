# Assay Day 6 — Worker reliability and failure recovery

Scope: make the Day 5 ingestion worker survive failures. **No retrieval, no search, no RAG evaluation, no `apps/api` change, no migration.**

## 1. Schema: no migration needed

The Day 2 `jobs` table already has everything: `status` (CHECK: `queued, running, succeeded, failed, dead, canceled`), `attempts`, `max_attempts` (default 5), `run_after`, `locked_by`, `locked_at`, `heartbeat_at`, `last_error`, `finished_at`, plus the indexes `jobs_claim_idx` and `jobs_running_idx(heartbeat_at) WHERE status='running'` (made for the reaper). Day 6 only changes how the worker uses these columns.

## 2. Job lifecycle and state transitions

```
queued ──claim (attempts+1)──▶ running ──success──────────────────────────▶ succeeded
  ▲                              │ ├─ document deleted meanwhile ──────────▶ canceled
  │                              │ ├─ permanent error ─────────────────────▶ failed
  │  retryable error / reaper    │ ├─ retryable error, attempts == max ────▶ dead
  └──── attempts < max, ◀────────┘ └─ shutdown release (attempts-1) ───────▶ queued (run_after = now)
        run_after = now + backoff
```

| From | To | Trigger | Who |
|---|---|---|---|
| queued | running | claim, `attempts + 1` | worker (`FOR UPDATE SKIP LOCKED`) |
| running | succeeded | final transaction commits | owning worker |
| running | canceled | document deleted while processing | owning worker |
| running | failed | **permanent** error | owning worker |
| running | queued | **retryable** error, `attempts < max_attempts` | owning worker, or reaper |
| running | dead | retryable error (or crash) and `attempts >= max_attempts` | owning worker, or reaper |
| running | queued | graceful shutdown released the job (attempt refunded) | owning worker |

`failed` means "retrying cannot help" (bad file, missing object, 4xx from provider). `dead` means "it kept failing for infrastructure reasons and we gave up" (can be requeued by hand once the cause is fixed).

Rules that make this safe:
- **The claim counts the attempt.** A job that kills its worker every time (poison pill) therefore runs out of attempts and becomes `dead`; it cannot loop forever.
- **Every transition is guarded by `locked_by`** (`UPDATE ... WHERE status='running' AND locked_by = me`). The reaper holds the row lock instead. A worker that lost its job changes nothing.
- **Job row, `document_index_status` and `documents` change in the same transaction.** No state where the job says retry and the document says failed.
- **Final write is one atomic transaction** (Day 5), which also marks the job `succeeded`. There is no window between "data written" and "job done".

## 3. Retry and backoff

`delay = min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS × 2^(attempts-1)) × (0.5 + random())` (jitter 50–150 %, so a recovering provider is not hit by every job at once). The attempt number is the one the claim already counted.

| Attempt that failed | Typical wait (base 5 s, cap 900 s) |
|---|---|
| 1 | ~5 s (2.5–7.5) |
| 2 | ~10 s |
| 3 | ~20 s |
| 4 | ~40 s |
| 5 (max) | no retry → `dead` |

While waiting, the document's index status is `queued` with a human-readable message ("Attempt 2 of 5 failed: … Retrying in about 10s."). When retries are exhausted the index status and the document become `failed`, unless another recipe of the same document is already `ready`.

## 4. Retryable vs non-retryable (explicit allow-list)

| Retryable (will retry) | Permanent (`failed`, no retry) |
|---|---|
| S3/SeaweedFS HTTP 5xx, 429, throttling, timeouts, connection errors (`BotoCoreError`) | Parse errors, unsupported type, empty text |
| Embedding provider 5xx/429/timeouts that outlast in-call retries | Provider 4xx (bad key, bad request) |
| Provider returned an unexpected response format | Dimension / vector-count mismatch |
| `psycopg.OperationalError`, `InterfaceError`, `TimeoutError`, `ConnectionError` | Missing S3 object, size or SHA mismatch |
| | Recipe/payload errors, **any unknown exception** |

Unknown exceptions are deliberately permanent: a code bug should not be retried five times in a row, and Day 5's test `test_unexpected_exception…` (`== "failed"`) stays valid. Add a new retryable cause by raising `IngestionError(..., retryable=True)`.

Infrastructure errors are stored as the generic message "A temporary infrastructure problem interrupted processing." (no connection strings or hostnames in user-visible fields).

## 5. Stale-job reaper

A worker proves it is alive by updating `heartbeat_at` every `HEARTBEAT_INTERVAL_SECONDS`. Every `REAPER_INTERVAL_SECONDS` each worker (between jobs) runs the reaper: it finds `running` jobs whose `COALESCE(heartbeat_at, locked_at, created_at)` is older than `STALE_JOB_SECONDS`, and treats each as a retryable failure (→ `queued` with backoff, or `dead`). It uses `FOR UPDATE SKIP LOCKED`, one job per transaction, so several reapers never handle the same job twice. Settings validation enforces `STALE_JOB_SECONDS >= 3 × HEARTBEAT_INTERVAL_SECONDS`.

Recovery latency after a crash ≈ `STALE_JOB_SECONDS` + up to `REAPER_INTERVAL_SECONDS` + backoff (defaults: ~60 + 30 + ~5 s).

## 6. Crash and failure scenarios

| Scenario | What happens |
|---|---|
| `kill -9` / OOM / power loss mid-job | Heartbeat stops → reaper requeues (or `dead` if attempts exhausted) → another worker reprocesses. Chunk upsert + embedding cache make reprocessing idempotent: no duplicate chunks. |
| Crash after commit | Impossible to lose: data and `succeeded` are the same transaction. |
| Worker stalls (GC pause, laptop sleep), reaper requeues, worker wakes up | Heartbeat sees 0 rows → `lost`; next checkpoint raises `OwnershipLost` → outcome `abandoned`; nothing written. Its final transaction also checks ownership. |
| Postgres connection drops | Inside a job: retryable. In the loop: close, sleep `min(30, 2^failures)`, reconnect. `--once` gives up after 3 failures. |
| S3 / provider outage | Retryable with backoff; `dead` after `max_attempts`; document marked failed with a clear message. |
| Poison pill (crashes the process every time) | Each claim costs an attempt → `dead` after `max_attempts`. |
| SIGTERM (deploy, `docker stop`) | Stop claiming; finish the current job. After `SHUTDOWN_GRACE_SECONDS` or a second signal, the job is released at its next checkpoint (`queued`, attempt refunded). |
| SIGKILL after the grace period | Same as a crash: reaper. |
| Two reapers at once | `SKIP LOCKED`: each job handled once. |
| Document deleted while the job waits for retry | Next run notices `deleted_at` → `canceled`. |

## 7. Observability

- Structured `key=value` logs for: claim, retry scheduled (job, attempt n/max, delay, error class), dead, reaped (job, silent seconds, previous worker), ownership lost, shutdown requested, worker stopped (jobs count, reason).
- `python -m evalrag_ai.worker.admin status [--dead N]` — read-only: counts by type/status, due and oldest waiting, waiting for retry delay, running and stale, last failed/dead jobs with errors. (Needs the same env as the worker.)

## 8. New settings

| Variable | Default | Meaning |
|---|---|---|
| `RETRY_BASE_SECONDS` | 5 | first backoff |
| `RETRY_MAX_SECONDS` | 900 | backoff cap |
| `STALE_JOB_SECONDS` | 60 | heartbeat silence before a job is considered orphaned |
| `REAPER_INTERVAL_SECONDS` | 30 | how often a worker runs the reaper |
| `REAPER_BATCH_SIZE` | 20 | max jobs reaped per pass |
| `SHUTDOWN_GRACE_SECONDS` | 30 | drain time after the first SIGTERM |

## 9. Implementation vs verification

**Implementation** (what changes): see README "Files". Nine Day 5 files get small edits (delivered whole **and** as a patch); fourteen files are new.

**Verification** (what was actually run, in my sandbox: Python 3.13, Postgres 16.15 with the real migrations and the three roles, moto for S3, fake embeddings):

| Check | Result |
|---|---|
| Day 5 suite before Day 6 changes | 67 passed |
| Same Day 5 tests after Day 6 changes (no assertion weakened) | passed |
| Full normal suite (unit + integration), run 3× | 112 passed each time |
| Chaos suite (`pytest -m chaos`): random SIGKILLs, SIGTERM idle, SIGTERM drain, SIGTERM release | 4 passed; the kill run: 4 kills, 6 docs, 0 problems |
| `scripts/chaos_kill_worker.py` against a fake S3 | exit 0, cleaned up all rows and objects |
| Mutation checks (safeguard removed → a test must fail) | attempts not counted, no max-attempts check, no ownership guard, no backoff, reaper disabled, `SKIP LOCKED` removed, last checkpoint ignored: all caught (two survived at first; I added tests for them) |
| `admin status`, real worker start and SIGTERM exit 0 | worked |

A real bug found by the tests while building: the reconnect counter was reset right after connecting, so backoff never grew and `--once` never gave up. Fixed before delivery.

**Not tested:** your Windows/WSL machine, SeaweedFS, Docker/compose, real Gemini, the Node API/e2e script after Day 6 (not re-run; the Python side is covered by integration tests and `apps/api` is untouched).

## 10. Limitations

- The reaper runs only inside worker loops (a worker that is busy on a long job does not reap). Keep at least two workers or accept the delay.
- A single hanging embedding/S3 call is interrupted only at the next checkpoint; the final embed call cannot be cancelled mid-call.
- Unknown exceptions are permanent by design.
- `dead` jobs are not auto-requeued; there is no admin "retry" command yet.
- `token` chunking is still unsupported (Day 5).
- Chaos timings are shortened by the test env; real defaults recover in about a minute and a half.
