#!/usr/bin/env bash
# Day 4 smoke test against a RUNNING API (default http://localhost:4000) that has S3 configured.
# Needs: bash, curl, node. Usage:  bash scripts/smoke-upload.sh [base-url]
set -u
BASE="${1:-http://localhost:4000}"
DIR="$(mktemp -d)"; trap 'rm -rf "$DIR"' EXIT
EMAIL="smoke-up-$(date +%s)-$RANDOM@example.com"
PASS="correct horse battery staple"
fails=0
json() { node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{const v=JSON.parse(s);const r=process.argv[1].split(".").reduce((a,k)=>a==null?a:a[k],v);console.log(r===undefined?"":r)}catch{console.log("")}})' "$1"; }
check() { if [ "$2" = "$3" ]; then echo "  PASS  $1"; else echo "  FAIL  $1  (expected '$2', got '$3')"; fails=$((fails+1)); fi; }
req() { curl -s -o "$DIR/body" -w '%{http_code}' "$@"; }

printf 'Assay smoke document %s\nSecond line.\n' "$RANDOM$RANDOM" > "$DIR/note.txt"
printf '%%PDF-1.4\nnot really a pdf but has the magic\n' > "$DIR/fake.pdf"
printf '%%PDF-1.4\n' > "$DIR/liar.txt"; printf '\000\001\002binary' >> "$DIR/liar.txt"
printf 'MZ\220\000 exe' > "$DIR/evil.exe"

echo "== setup"
check "readyz (db + storage)" 200 "$(req "$BASE/readyz")"
check "storage reported ok" ok "$(json checks.storage < "$DIR/body")"
req -X POST "$BASE/v1/auth/register" -H 'Content-Type: application/json' \
  -d "{\"email\":\"$EMAIL\",\"password\":\"$PASS\",\"displayName\":\"Smoke Upload\"}" >/dev/null
TOKEN=$(json accessToken < "$DIR/body")
req -X POST "$BASE/v1/workspaces" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"name":"Smoke Uploads"}' >/dev/null
WS=$(json slug < "$DIR/body")
H="Authorization: Bearer $TOKEN"
D="$BASE/v1/workspaces/$WS/documents"

echo "== upload"
check "upload txt -> 202" 202 "$(req -X POST "$D" -H "$H" -F "file=@$DIR/note.txt;type=text/plain")"
DOC=$(json document.id < "$DIR/body"); JOB=$(json job.id < "$DIR/body")
check "document status uploaded" uploaded "$(json document.status < "$DIR/body")"
check "same bytes, other name -> 200 dedupe" 200 "$(req -X POST "$D" -H "$H" -F "file=@$DIR/note.txt;filename=renamed.txt")"
check "dedupe returns same id" "$DOC" "$(json document.id < "$DIR/body")"
check "deduplicated flag" true "$(json deduplicated < "$DIR/body")"
check "upload pdf -> 202" 202 "$(req -X POST "$D" -H "$H" -F "file=@$DIR/fake.pdf")"

echo "== rejections"
check "exe -> 415" 415 "$(req -X POST "$D" -H "$H" -F "file=@$DIR/evil.exe")"
check "txt that is really binary -> 415" 415 "$(req -X POST "$D" -H "$H" -F "file=@$DIR/liar.txt")"
check "no file -> 422" 422 "$(req -X POST "$D" -H "$H" -F "note=hello")"
check "no token -> 401" 401 "$(req -X POST "$D" -F "file=@$DIR/note.txt")"

echo "== read"
check "list -> 200" 200 "$(req "$D" -H "$H")"
check "two documents listed" 2 "$(node -e 'console.log(JSON.parse(require("fs").readFileSync(process.argv[1],"utf8")).documents.length)' "$DIR/body")"
check "get one -> 200" 200 "$(req "$D/$DOC" -H "$H")"
check "job -> 200" 200 "$(req "$BASE/v1/workspaces/$WS/jobs/$JOB" -H "$H")"
check "reindex -> 202" 202 "$(req -X POST "$D/$DOC/reindex" -H "$H")"
check "delete -> 204" 204 "$(req -X DELETE "$D/$DOC" -H "$H")"
check "get after delete -> 404" 404 "$(req "$D/$DOC" -H "$H")"

echo
if [ "$fails" -eq 0 ]; then echo "ALL SMOKE CHECKS PASSED"; else echo "$fails CHECK(S) FAILED"; exit 1; fi
