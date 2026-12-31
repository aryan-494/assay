# Assay web — authenticated workspace shell

Next.js App Router, React, TanStack Query, React Hook Form and Zod. The
framework-independent verified chat transport is tested separately. The
current shell includes sign-in, registration, workspace selection/creation,
private conversation navigation and read-only durable history. The streaming
composer and interactive citation panel are the following checkpoint.

## Boundary

The browser talks to the API via relative same-origin `/v1/...` fetches.
The future Next app must proxy those paths unchanged to the API (including
`Set-Cookie` on auth and streaming SSE responses). The Python AI service,
internal JWT signing key, Gemini key and database are never browser
dependencies. Keep the private service out of public ingress.

- `api-client.ts`: in-memory access token, HttpOnly refresh cookie, CSRF
  header, same-origin credential policy, one refresh-on-401 retry, serialized
  auth mutations, and per-instance single-flight refresh. Use one instance
  per browser session, not a server-global instance. Web Locks serialize
  cookie rotations across participating tabs when available. If not
  supported, serialization is only within the client instance. A different
  user returned on refresh invalidates the old operation rather than retrying
  as the new account. Logout clears memory and aborts protected browser I/O
  immediately; if its HTTP call fails, retry logout to invalidate the cookie.
  The API's short-lived access tokens in other tabs may survive until expiry.
- `chat-contract.ts`: bounded DTO and SSE event validation, expected
  identity/grounding/refusal/citation checks, plain-text citation segments.
  No raw HTML rendering. Only canonical markers backed by real citation
  metadata become interactive chips.
- `sse-frames.ts`: dependency-free browser mirror of the validated API byte
  decoder. It supports fragmented/coalesced UTF-8, LF/CRLF, bounded frames
  and literal keepalive comments. Keep it synchronized with the API dialect.
- `chat-stream.ts`: step snapshots during generation, strict event order
  and identity, exactly one staged answer/citation pair, final integrity
  check, clean EOF required to publish. No automatic SSE reconnect or retry
  after admission. A connection loss is NOT proof of cancellation/failure.

A client session gate and account-scoped TanStack Query keys protect against
accidental browser cache reuse. The cache is cleared on identity transitions,
and the API independently enforces every permission. Next rewrites /v1 paths
to an operator-configured API origin. A server-side redirect based on the refresh cookie is not appropriate
because the cookie scope is deliberately `/v1/auth`. Use a client-side
session gate and preserve API authorization as the security boundary.
No localStorage/sessionStorage or access-token cookies should be added.

The client reads the latest 50 conversations and the latest 20 paired turns
(the public API has bounded limits but no cursor pagination yet). Regular
request deadline 20s, stream deadline 120s; detached turns may continue on
the server beyond the browser deadline. For recovery read the authoritative
turn by its user-message UUID, or replay the same ID and unchanged input.
An explicit Stop calls the cancel endpoint; unmount aborts the browser
subscriber only. Never generate a new ID as an automatic retry.

## Run locally

From the repository root:

    pnpm install
    pnpm --filter web run typecheck
    pnpm --filter web run test:core
    pnpm --filter web run build

Start the existing Express API separately on port 4000 with the local
PostgreSQL and object storage services running. Then:

    pnpm --filter web dev

Open http://127.0.0.1:3000. The web server uses a single validated
ASSAY_API_ORIGIN (default http://127.0.0.1:4000); set it before the Next build
and start if the API origin differs. Do not set public environment variables
for provider credentials or expose the AI service. Auth refresh cookies keep
the /v1/auth path because the rewrite preserves it. Use HTTPS and secure
cookies when deployed.

For conversations to be mounted, the API must have AI_SERVICE_URL and its
separate internal secret configured. Creating and reading conversations do
not call Gemini. If the private service is down, API readiness reports AI
down even while conversation management remains possible; answer generation
cannot succeed in this state.

This shell uses CSS design tokens and responsive layout rather than a
component library/Tailwind setup. It does not include the interactive composer,
feedback, trace, upload, evaluation or benchmark UI yet. Browser rendering,
the complete Next production build, and streaming proxy acceptance must be
verified in the normal project environment.

## Tests

    pnpm --dir apps/api exec tsc --project ../web/tsconfig.core.json
    pnpm --filter web run typecheck
    pnpm --filter web run test:core

Native tests exercise the actual public SSE encoder, malformed streams,
session rotation, proxy destination, user-scoped query keys and safe UI errors.
They do not launch Next.js or a browser.
