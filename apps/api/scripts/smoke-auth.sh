#!/usr/bin/env bash
# End-to-end smoke test against a RUNNING API (default http://localhost:4000).
# Needs: bash, curl, node. Usage:  bash scripts/smoke-auth.sh [base-url]
set -u
BASE="${1:-http://localhost:4000}"
JAR="$(mktemp)"; trap 'rm -f "$JAR"' EXIT
EMAIL="smoke-$(date +%s)-$RANDOM@example.com"
PASS="correct horse battery staple"
fails=0

json() { node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{const v=JSON.parse(s);const r=process.argv[1].split(".").reduce((a,k)=>a==null?a:a[k],v);console.log(r===undefined?"":r)}catch{console.log("")}})' "$1"; }
check() { # name expected actual
  if [ "$2" = "$3" ]; then echo "  PASS  $1"; else echo "  FAIL  $1  (expected '$2', got '$3')"; fails=$((fails+1)); fi
}
req() { curl -s -o /tmp/smoke_body -w '%{http_code}' "$@"; }

echo "== health"
check "GET /healthz" 200 "$(req "$BASE/healthz")"
check "GET /readyz (database reachable)" 200 "$(req "$BASE/readyz")"

echo "== register + me"
code=$(req -c "$JAR" -X POST "$BASE/v1/auth/register" -H 'Content-Type: application/json' \
  -d "{\"email\":\"$EMAIL\",\"password\":\"$PASS\",\"displayName\":\"Smoke Test\"}")
check "register -> 201" 201 "$code"
TOKEN=$(json accessToken < /tmp/smoke_body)
check "me with token -> 200" 200 "$(req "$BASE/v1/me" -H "Authorization: Bearer $TOKEN")"
check "me without token -> 401" 401 "$(req "$BASE/v1/me")"
check "duplicate register -> 409" 409 "$(req -X POST "$BASE/v1/auth/register" -H 'Content-Type: application/json' -d "{\"email\":\"$EMAIL\",\"password\":\"$PASS\",\"displayName\":\"X\"}")"

echo "== refresh rotation"
check "refresh without CSRF header -> 403" 403 "$(req -b "$JAR" -X POST "$BASE/v1/auth/refresh")"
cp "$JAR" "$JAR.old"
check "refresh -> 200" 200 "$(req -b "$JAR" -c "$JAR" -X POST "$BASE/v1/auth/refresh" -H 'X-Requested-With: smoke')"
TOKEN=$(json accessToken < /tmp/smoke_body)
check "new access token works" 200 "$(req "$BASE/v1/me" -H "Authorization: Bearer $TOKEN")"
check "replaying the OLD refresh token -> 401" 401 "$(req -b "$JAR.old" -X POST "$BASE/v1/auth/refresh" -H 'X-Requested-With: smoke')"
check "reuse detected" refresh_reuse_detected "$(json code < /tmp/smoke_body)"
check "newest token is dead too (family revoked)" 401 "$(req -b "$JAR" -X POST "$BASE/v1/auth/refresh" -H 'X-Requested-With: smoke')"

echo "== login, workspace, members"
check "login -> 200" 200 "$(req -c "$JAR" -X POST "$BASE/v1/auth/login" -H 'Content-Type: application/json' -d "{\"email\":\"$EMAIL\",\"password\":\"$PASS\"}")"
TOKEN=$(json accessToken < /tmp/smoke_body)
check "wrong password -> 401" 401 "$(req -X POST "$BASE/v1/auth/login" -H 'Content-Type: application/json' -d "{\"email\":\"$EMAIL\",\"password\":\"nope nope nope\"}")"
check "create workspace -> 201" 201 "$(req -X POST "$BASE/v1/workspaces" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"name":"Smoke Workspace"}')"
WS=$(json slug < /tmp/smoke_body)
check "get workspace by slug -> 200" 200 "$(req "$BASE/v1/workspaces/$WS" -H "Authorization: Bearer $TOKEN")"
check "set daily budget -> 200" 200 "$(req -X PATCH "$BASE/v1/workspaces/$WS" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"dailyBudgetUsd":5}')"
check "list members -> 200" 200 "$(req "$BASE/v1/workspaces/$WS/members" -H "Authorization: Bearer $TOKEN")"
check "unknown workspace -> 404" 404 "$(req "$BASE/v1/workspaces/does-not-exist-xyz" -H "Authorization: Bearer $TOKEN")"

echo "== logout"
check "logout -> 204" 204 "$(req -b "$JAR" -c "$JAR" -X POST "$BASE/v1/auth/logout" -H 'X-Requested-With: smoke')"

echo
if [ "$fails" -eq 0 ]; then echo "ALL SMOKE CHECKS PASSED"; else echo "$fails CHECK(S) FAILED"; exit 1; fi
