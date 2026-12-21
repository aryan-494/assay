# Assay — Day 4: document upload, dedupe, storage, ingestion jobs

## Numbering note
The blueprint's day table puts workspaces/RBAC on "Day 4" — that already shipped inside the Day 3 pack.
This pack implements the next unbuilt row (blueprint "Day 5"): streaming upload, SHA-256 dedupe,
content-addressed storage, job enqueue. Acceptance criterion A1: 100 concurrent identical uploads
-> exactly 1 document and 1 ingestion job (covered by a test).

## API
| Method | Path | Permission | Result |
|---|---|---|---|
| POST | /v1/workspaces/:ws/documents | document:write | 202 new, 200 duplicate (`deduplicated: true`) |
| GET | /v1/workspaces/:ws/documents | document:read | keyset-paginated list (`limit`, `cursor`, `status`) |
| GET | /v1/workspaces/:ws/documents/:id | document:read | document + per-recipe index status |
| DELETE | /v1/workspaces/:ws/documents/:id | document:write | 204, soft delete, cancels queued jobs |
| POST | /v1/workspaces/:ws/documents/:id/reindex | document:write | 202, reuses an active job if one exists |
| GET | /v1/workspaces/:ws/jobs/:id | document:read | job progress (no payload) |

Upload: multipart/form-data, one field `file`. Types: pdf, docx, md/markdown, txt. The extension must match
the sniffed content; stored mime type comes from the verified type, never the client header.
Rejections: 413 too large, 415 unsupported/mismatch, 422 empty/no file, 400 malformed/aborted, 429 rate limit, 503 storage down.

## Flow
1. busboy streams the file -> SniffGate (type check on first 8 KB) -> HashAndLimit (SHA-256, size cap) -> S3 multipart to `tmp/{ws}/{uploadId}`.
2. Fast path: live document with same hash in this workspace -> return it.
3. Copy temp -> `documents/{ws}/{sha256hex}` BEFORE the DB transaction.
4. One `withTenant` transaction: insert document (`ON CONFLICT (workspace_id, content_sha256) WHERE deleted_at IS NULL DO NOTHING`),
   default index config (lazy), index status row, `ingest_document` job (`dedupe_key = ingest:{docId}:{cfgId}`), audit row.
5. Temp object always removed.

Deliberate deviation from the blueprint: the blueprint moves the object after commit; here it is copied before.
Invariant gained: a document row never points at a missing object. Crash windows only leave an orphan final
object (storage cost) or a stale temp object (hourly sweeper, 24 h).

## Database
No migration. Every table already exists in `0000_init_schema.sql`. `npx tsx src/db/check-schema.ts` still reports 29 tables / 293 column.

## Environment

See `../apps/api/env.day4.example`. All new variables are read by `src/config/uploads.ts` (separate from the Day 3 `env.ts`).

Errors name the variable, never the value.

Uploads are optional:
- No upload variables: API boots normally.
- Partial configuration: fails fast with missing variable names.
- Complete configuration: enables S3-backed uploads.

For local MinIO, publish ports 9000 (API) and 9001 (console) on the MinIO service in `compose.yaml` if the API runs on the host.

Set `S3_CREATE_BUCKET=true` to create the bucket automatically, or create it manually in the MinIO console.

## Known limits (honest list)
- Magic-byte checks look at the start of the file only; PDFs/DOCX are not fully validated until the worker parses them.
- UTF-16 text files are rejected.
- No chunks/debug endpoint yet (no chunk data until the Python worker exists).
- Soft delete keeps bytes. A future retention job must confirm no live document shares the content-addressed key before purging.
- Only temp objects are swept; orphan final objects are not reconciled.
- Rate limiter is in-memory (per API process).
- Roughly 10 MiB of multipart buffer per concurrent upload.
- Rejected uploads send `Connection: close` (413/415/400) so the client stops sending the body.
- Tests use `s3rver` (in-process fake S3), not MinIO itself. Run `scripts/smoke-upload.sh` once against real MinIO.
- The Python worker that claims jobs (`FOR UPDATE SKIP LOCKED`) is a later day; until then jobs stay `queued`.
