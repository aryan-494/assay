# Assay web — verified chat transport core

This checkpoint is framework-independent browser TypeScript. It deliberately
precedes the Next.js app, so the transport can be validated without a new
dependency graph, browser bundle or build tooling.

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

Auth route guarding, query cache invalidation on identity change, UI
components, Next rewrites and real browser acceptance are the next phase.
A server-side redirect based on the refresh cookie is not appropriate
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

## Checks

From the repository root, with Node 24+ and the API's already-installed
TypeScript compiler:

    pnpm --dir apps/api exec tsc --project ../web/tsconfig.core.json
    node --test apps/web/tests/*.test.mjs

No new packages, schema changes or secrets required. The tests exercise the
actual public SSE encoder plus mock fetch, not a real browser or live Gemini.
