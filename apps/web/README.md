# Assay web — authenticated verified chat

Next.js App Router, React, TanStack Query, React Hook Form and Zod. The
framework-independent verified chat transport is tested separately. The
current shell includes sign-in, registration, workspace selection/creation,
private conversation navigation, durable history, a verified answer composer,
step progress, explicit cancellation, same-ID recovery and an interactive source panel.

## Boundary

The browser talks to the API via relative same-origin `/v1/...` fetches.
Next proxies those paths unchanged to the API (including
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

This app uses CSS design tokens and responsive layout rather than a
component library/Tailwind setup. Feedback, historical trace inspection,
upload, evaluation and benchmark UI are not part of this checkpoint.
The source inspector displays stored citation excerpts, not remote PDF
previews or arbitrary download URLs.

## Verified turn lifecycle

- **Send:** a cryptographically random user-message UUID is assigned once
  to normalized question text and the requested top-k. The controller
  reserves the pending delivery synchronously, so rapid clicks cannot make
  a second submission. The server remains the authority for admission,
  budgets, membership and conversation serialization.
- **Progress:** the current browser subscriber can see bounded node names
  and timings. Draft text and citations stay in the SSE validator until
  its complete, identity-matching terminal event and clean EOF. A separately
  read terminal database row is also authoritative. No partial draft is
  rendered. A grounded indicator describes the server's verification
  verdict, not an independent guarantee that every claim is true.
- **Complete/refused/failed:** an authoritative terminal view bridges the
  history refresh. A recorded failure has no answer; a refusal can have
  the approved refusal text but no citations. Chitchat is not marked
  grounded. Unknown prices are shown as unavailable, not zero cost.
  A subsequent new question waits for refreshed history to confirm the
  previous terminal turn.
- **Uncertain:** network loss, truncated SSE, protocol failure or an
  unrecorded failure does not prove the server failed. Use Check status
  to read the exact user-message ID, or explicitly retry the same request.
  The original ID, question and top-k are immutable for that retry.
  A known accepted assistant ID remains bound across retries. A 404 is
  not proof of non-admission. Only when no acceptance was observed and
  the exact read returns 404 can the user explicitly return to the draft;
  the warning explains that a new send has a new ID and cannot cancel an
  earlier request. There is no automatic resubmission.
- **Waiting:** a known saved active turn is polled through history (1.5 s
  while visible). A stale active read cannot overwrite a terminal result.
  Historical turns have no fabricated step timeline. Current step
  snapshots and unresolved request input live only in component memory;
  after a full reload, the saved history is the recovery mechanism. If a
  request never reached the server, that local draft cannot be recovered.
- **Stop:** sends POST to the cancel endpoint with the user-message UUID.
  An acknowledgment is not a final result. Navigating away, unmounting
  or logging out disconnects the browser subscriber instead of implicitly
  cancelling the server's work. Explicit cancel may fail across API
  replicas; refresh the saved status in that case.
- **Sources:** click a canonical citation number to inspect its saved
  filename, page and excerpt. The selected citation is highlighted. A
  deleted document still has a saved excerpt if the database retains it.
  The inspector is non-modal and collapses below the thread/composer on
  narrow screens. Escape or Close returns focus to the triggering button.
  Text is rendered as React text, never injected HTML.

## Browser acceptance (run locally)

With PostgreSQL, the Express API and private Python query service configured
as described in the Day 13 service runbook, start the web app at
http://127.0.0.1:3000. Use a test account and a workspace with an ingested
policy document; a live Gemini call can consume quota or cost money.

1. Sign in, choose the workspace, create a conversation and submit a
   question the document answers. Check that execution steps appear before
   the final grounded text and that no draft text appears while verifying.
2. Click a citation chip and the source-count button. Check the corresponding
   saved excerpt and page. Repeat at desktop width and at 390px wide: the
   thread, source panel, and send controls must remain reachable. Close
   using both the button and Escape with keyboard focus in the panel.
3. Refresh the tab. Confirm the saved answer, citations and status remain
   available without rerunning the model.
4. Start a new question, navigate away, and return. The admitted turn
   should still be visible as active or terminal; navigation must not
   trigger a cancel POST. Check the browser Network panel.
5. Test Stop during an active turn. The UI must show a cancellation request
   rather than claim immediate failure. Refresh until terminal.
6. Disable the browser network during a submission, then reconnect and use
   Check status. If the original attempt is uncertain, use Retry same
   message and confirm the request body and UUID match the original POST.
   Do not use a new ID to simulate recovery.
7. Ask an unanswerable question. Confirm refusal/failed status has no
   fabricated source. Test a viewer account and account switch; no prior
   account's thread or source panel may carry over.

Use the local typecheck, native suite and Next production build as
independent gates. The native suite alone is not a browser rendering,
Next proxy or live provider acceptance test.

## Tests

    pnpm --dir apps/api exec tsc --project ../web/tsconfig.core.json
    pnpm --filter web run typecheck
    pnpm --filter web run test:core

Native tests exercise the actual public SSE encoder, malformed streams,
session rotation, proxy destination, user-scoped query keys, safe UI errors,
controller admission/recovery/cancel races, and the controller connected to
the real browser transport with scripted fetch responses. They do not launch
Next.js, a real browser, the database, or Gemini.
