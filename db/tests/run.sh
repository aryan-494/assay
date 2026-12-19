#!/bin/sh
# Runs inside the postgres container:  pnpm db:test
set -eu
DB="${POSTGRES_DB:?}"
echo "== roles check (as owner)"
psql -v ON_ERROR_STOP=1 -q -U evalrag_owner -d "$DB" -f /db/tests/roles_check.sql 2>&1 | grep -E "PASS|FAIL|ERROR|PASSED" | sed 's/^psql:[^ ]* //'
echo "== schema smoke test (as app role, RLS active)"
psql -v ON_ERROR_STOP=1 -q -U evalrag_app -d "$DB" -f /db/tests/schema_smoke.sql 2>&1 | grep -E "PASS|FAIL|ERROR|PASSED" | sed 's/^psql:[^ ]* //'
