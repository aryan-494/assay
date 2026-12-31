# Day 13 — cross-service and browser acceptance

This checkpoint follows the verified interactive chat UI (a936c46 on
the local project branch). It introduces **only test fixtures, opt-in
tests, and this runbook**, with no runtime dependency, migration, or
production-contract changes.

The alternate Day 13 implementation pack was used as a source of
test ideas, not applied as a replacement. Its SSE event payloads,
retry semantics, service factory and migration assumptions differ.

## What the gate exercises

    Chromium / Next production build
        -> same-origin /v1 proxy
        -> Express auth, tenant membership, RBAC, chat admission
        -> body-bound HS256 JWT
        -> actual Uvicorn private service
        -> actual AnswerPipeline (agentic + verification mandatory)
        -> FTS and evidence checks (PostgreSQL)
        -> durable run and provider call accounting
        -> API transaction matches run and saves message + citations
        -> strict SSE reader publishes only the committed result

The only scripted component is the LLM. Two synthetic tenants store
different refund policies (14 and 21 days). Scripted generation
derives its answer from the retrieved passage, not an external provider.
The tests verify the exact expected evidence and account boundaries.
No live Gemini requests are made. The fixture has an explicit opt-in
flag, an ephemeral loopback port and a randomly generated service key;
it is not a production service entrypoint.

## Run cross-service acceptance

From repository root, with the existing local service virtualenv and
test database:

    docker compose up -d --wait postgres seaweedfs
    docker compose stop worker
    pnpm --dir apps/api run db:migrate
    pnpm --dir apps/api run db:check
    export ASSAY_PYTHON="$HOME/.local/share/assay/service-py314/bin/python"
    "$ASSAY_PYTHON" -c 'import fastapi, uvicorn, jwt, psycopg, evalrag_ai'
    ASSAY_SERVICE_E2E=1 pnpm --dir apps/api run test tests/integration/chatServiceE2E.test.ts

Expected: six passing real-service tests. Without the opt-in flag,
the suite skips intentionally. With the flag, missing Python or DB
settings fail instead of silently skipping. Use the test database;
the fixture creates random test accounts/workspaces and deletes
only those it created on normal teardown. A hard kill may leave
test records behind.

Test cases: committed grounded response and call-token totals,
terminal replay with no extra run, insufficient evidence refusal,
tenant-specific retrieval and access isolation, detached browser
subscriber completion, and explicit cancellation of the Python run.

## Run production browser acceptance

This suite requires local Chromium and Playwright. Install Playwright
outside the monorepo so package.json and the lockfile remain unchanged.
If Chromium reports missing system libraries, install only the
required local browser prerequisites (see Playwright's installation
diagnostics). Ensure ports 3000 and 4000 are unused; stop existing dev
servers yourself if necessary.

    export BROWSER_TOOLS="$HOME/.local/share/assay/day13-browser"
    mkdir -p "$BROWSER_TOOLS"
    npm install --prefix "$BROWSER_TOOLS" --no-audit --no-fund --save-exact playwright
    "$BROWSER_TOOLS/node_modules/.bin/playwright" install chromium
    export ASSAY_PLAYWRIGHT_MODULE="$BROWSER_TOOLS/node_modules/playwright/index.mjs"
    export ASSAY_PYTHON="$HOME/.local/share/assay/service-py314/bin/python"
    ASSAY_API_ORIGIN=http://127.0.0.1:4000 NEXT_TELEMETRY_DISABLED=1 pnpm --filter web run build
    ASSAY_BROWSER_E2E=1 pnpm --dir apps/api run test tests/e2e/day13Browser.test.ts

Expected: two passing browser tests. This starts a real Next
production server, Express server, and Python test service, and
closes them on teardown. Tests exercise real login, workspace and
conversation navigation, progress without a draft, verified citation
inspector, mobile layout, keyboard focus restoration, reload,
explicit Stop, logout and isolation after switching accounts.

Optional: set ASSAY_E2E_SHOTS to a private local directory before
running the browser tests to capture desktop/mobile screenshots
containing only the synthetic test corpus. Do not commit them.

## Evidence and limitations

The author environment syntactically checked the new Python and
TypeScript files and ran all 56 existing web-core tests. Real PostgreSQL,
the full installed Next application, and the browser fixture were not
available there as a combined execution environment; the local test
results must be recorded before claiming acceptance. The alternate
pack's test totals and mutation coverage do not apply to this branch.

This gate does not establish actual Gemini grounding quality, production
multi-replica cancellation, deployment capacity, end-to-end slow socket
backpressure, or provider pricing accuracy. Live-provider acceptance
remains opt-in. Run the regular Python/API/web suites and chaos tests
before merging the day. Preserve fail-closed verification and existing
tests if any of these acceptance runs expose a regression.
