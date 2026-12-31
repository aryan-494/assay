# Day 13 — Verified streaming chat

## Objective

Expose the existing retrieval, agentic orchestration, and semantic
verification pipeline through an authenticated, durable conversation
experience. The browser receives execution progress while a model is
working, but no generated draft is published before verification and
transactional persistence succeed.

## Architecture

    Browser (Next.js / React)
      | same-origin /v1 HTTP + SSE
      v
    Express API
      | session, workspace membership, RBAC, rate limits
      | chat admission, durable turn identity, heartbeat
      | signed body-bound JWT + bounded private SSE
      v
    FastAPI / Uvicorn private query service
      | bounded admission + request-scoped producer
      v
    AnswerPipeline (agentic + verification required)
      classify -> rewrite -> retrieve -> grade -> generate -> verify
                       bounded retries / regeneration
      | persisted query run, execution steps, logical LLM calls
      v
    PostgreSQL / pgvector (tenant-scoped transactions)

The API independently corroborates the persisted run and current
citation evidence before committing the assistant message and its
citations. The browser accepts the answer only after a complete,
identity-matching stream terminates cleanly, or from durable history.

The private service uses the plain synchronous pipeline driver so
one producer owns the database connection and provider stream.
The existing optional LangGraph CLI continues to share the pipeline
routing logic; the service does not require LangGraph.

## Internal service boundary

- Dedicated HS256 signing key, separate from the public access-token
  secret; short-lived tokens require issuer, audience, issued-at,
  expiration, workspace, user and request UUID claims.
- The signed SHA-256 body digest binds authentication to the exact
  transmitted bytes. Tenant identity comes from the verified token.
- Strict bounded request and event contracts reject unknown fields,
  invalid identity, malformed frames and unverified results.
- Service-side configuration selects models, retrieval mode and
  verification budgets. The caller can select only bounded top-k
  and the pinned recipe permitted by workspace scope.
- Private loopback/network deployment, no public OpenAPI or docs.
  Health endpoints do not establish provider access or answer quality.
- A bounded one-frame producer queue and admission caps prevent an
  unbounded stream backlog. Cooperative cancellation signals the
  owning producer rather than manipulating its connection across threads.

## Durable conversation lifecycle

Migrations:

- `0001_chat_turns.sql`: durable paired-turn identity, tenant-scoped
  composite foreign keys, unique request and message identities,
  recipe pinning, heartbeat, terminal metadata, and forced RLS.
- `0002_chat_recipe_fk_deferrable.sql`: defer the recipe reference
  check until transaction commit to permit valid workspace cascade
  deletion without weakening cross-tenant integrity.

Admission atomically creates the user and assistant messages and their
turn. Only one active turn per conversation is permitted. Conversations
are private to their creator, including within the same workspace.

The client generates a user-message UUID once. The same ID and unchanged
input recover the existing terminal result without another model run;
changed input is rejected. Active duplicates are not treated as new
work. A pinned recipe and bounded history prevent changes to the
authorized request during replay.

The assistant's durable state follows pending -> streaming ->
complete/refused/failed. A persisted run must match the request ID,
workspace, recipe, question and settings. Finalization independently
checks the answer, verdict, terminal metadata, and each citation against
current source identity, filename, page and normalized excerpt. Citations,
assistant content and terminal metadata commit in one transaction.
No SQL transaction spans an external model call or socket write.

The lease, ownership checks and guarded terminal writes prevent a stale
attempt from publishing over a newer state. Membership is rechecked
before publication. An expired lease can be recovered on later admission;
it is not a background sweeper.

## Public API

Base: `/v1/workspaces/:ws/conversations`.

| Method | Relative path | Purpose |
| --- | --- | --- |
| POST | / | Create a private conversation |
| GET | / | List authorized conversations |
| GET | /:cid | Read conversation metadata |
| GET | /:cid/messages | Read bounded durable history |
| GET | /:cid/messages/:mid | Read the exact paired turn |
| POST | /:cid/messages | Admit a message and stream progress/result |
| POST | /:cid/messages/:mid/cancel | Request explicit cancellation |

The message path parameter is the user-message UUID. Write routes
require chat:ask and read routes require workspace:read, in addition
to tenant membership and conversation ownership.

The public SSE protocol distinguishes admission, run and step progress,
committed answer text, citations, terminal completion and safe errors.
Comments keep idle streams alive. A successful answer is emitted as one
committed token event, not live provisional model tokens. Pre-admission
failures use normal HTTP problem responses. Terminal replay does not
fabricate a prior progress timeline.

Ordinary browser disconnect detaches the subscriber without canceling
durable work. Explicit Stop, deadlines, lease failure, or shutdown can
cancel it. A cancel acknowledgment is not itself a terminal outcome.
Graceful server shutdown stops admission, drains work with a bounded
grace period, and closes the database pool after draining.

## Browser application

Next.js App Router, React, TypeScript, TanStack Query, React Hook Form,
Zod and responsive CSS provide:

- Registration, login, session restoration and logout.
- Memory-only access tokens and HttpOnly refresh cookies, request
  coalescing and one pre-admission refresh-on-401 retry.
- Account-scoped query caches and session-epoch checks preventing
  stale responses from appearing under another identity.
- Workspace selection/creation and protected conversation navigation.
- Verified chat, execution progress, explicit Stop, durable history,
  exact-ID status lookup and explicit same-message recovery.
- Interactive citation chips and a responsive source inspector with
  keyboard focus restoration; no raw HTML rendering.

The web server proxies only /v1 paths to an operator-selected API
origin. The browser never receives internal signing or provider keys.
Transport uncertainty does not trigger automatic resubmission or
prove that an admitted server-side turn failed.

## Verification record

Local WSL environment: Python 3.14.4, Node 26.15.1, pnpm 10.34.10,
PostgreSQL with pgvector, Next.js 16.5.3, actual Chromium.

| Gate | Result |
| --- | --- |
| PostgreSQL migration and schema drift | 30 tables, 304 columns match |
| API TypeScript / regular Vitest suite | typecheck passed; 356 passed, 8 opt-in skipped |
| Web TypeScript / production build | passed |
| Web core tests | 56 passed |
| Python regular suite | 1,207 passed, 4 chaos deselected |
| Private auth / contract / HTTP unittest suites | 6 / 25 / 22 passed |
| Private service PostgreSQL integration | 6 passed |
| Node-to-Python authenticated SSE contract | passed |
| Real-service API E2E (opt-in) | 6 passed |
| Production browser E2E (opt-in) | 2 passed |
| Worker chaos suite | 4 passed on final run |

The eight API opt-in tests skipped in the regular run were executed
separately and passed. The real-service and browser tests use actual
HTTP servers, actual PostgreSQL retrieval and persistence, and a
deterministic scripted model over a synthetic two-tenant corpus.
They do not contact Gemini. The Day 12 live-provider results are
separate evidence, not a Day 13 live-provider benchmark.

Two local environment/test issues were resolved:

- Chromium initially could not load libnspr4.so. Installing the
  Playwright Chromium system prerequisites allowed both production
  browser cases to pass without changing their assertions.
- The first final chaos run returned SIGTERM exit code -15 for the
  idle-worker test. The existing test used a fixed 1.5-second startup
  sleep, consistent with a signal-before-readiness race. A test-only
  fixture now reports an actual successful empty queue poll before
  SIGTERM. All original shutdown assertions remain. Three consecutive
  targeted runs and the full four-test chaos suite passed afterward.
  The production worker code was not changed.

## Operational boundaries and limitations

- Semantic verification is not a guarantee of factual truth.
- Capacity counters, rate limits and cancellation routing are
  process-local. Multiple replicas require distributed coordination
  or routing to the owning process.
- Recorded spend gates admission but are not a hard reservation for
  concurrent or unknown-price model calls.
- Cancellation is cooperative; some blocking dependencies can take
  time to unwind. A hard kill can leave unfinished run/turn rows.
- A succeeded Python run can coexist with an unsuccessful assistant
  publication; do not replay an uncommitted answer.
- Recovery uses durable history or the same request identity, not SSE
  Last-Event-ID resumption. History is bounded, not cursor-paginated.
- Acceptance is functional, not a load test or a deployment/SLA claim.
- Live Gemini through the complete browser stack, distributed
  cancellation, evaluation dashboards and provider pricing accuracy
  are not established by this checkpoint.

## Runbooks

- [Cross-service and browser acceptance](DAY13-ACCEPTANCE.md)
- [Frontend configuration and chat lifecycle](../apps/web/README.md)
- [Cited answer generation](GENERATION.md)
- [Semantic verification](DAY12.md)
