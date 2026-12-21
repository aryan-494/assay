# Assay — Day 5: Python ingestion worker (blueprint Day 6)

## Part 1 — Inspection report
I could not see your own `apps/ai` folder, only the Day 2-4 code and blueprint, so nothing here modifies `apps/api` and the
worker lives in its own package `apps/ai/src/evalrag_ai/` (name from blueprint section 3). If you already have a FastAPI app in
`apps/ai`, merge only the dependencies in `pyproject.toml`; no file here collides with a blueprint FastAPI path (`main.py`, `api/`).

| Area | Exists | Missing before Day 5 |
|---|---|---|
| Schema | `jobs`, `documents`, `index_configs`, `document_index_status`, `chunks`, `chunk_embeddings`, `embedding_cache`, `workspaces.corpus_version`; RLS FORCEd on tenant tables; `evalrag_worker` role (no BYPASSRLS, full table grants) | nothing: **no migration** |
| Node API | uploads, dedupe, `ingest_document` jobs (`dedupe_key`), default recipe (recursive 512/64, 768 dims, provider/model from env) | — |
| Python | — | package, worker, parsers, chunker, providers |

Mismatches and decisions:
- `jobs` and `workspace_members` are not under RLS; everything else is. The worker claims across tenants, then sets `app.workspace_id` per transaction.
- Recipe provider/model are copied from env at upload time. The worker refuses to embed when its own `EMBEDDING_PROVIDER/MODEL` differ from the recipe (mixing models in one index would silently corrupt retrieval).
- Only `chunk_strategy='recursive'` exists (Node creates nothing else); `'token'` fails the job with a clear message.
- Sizes and offsets are **Unicode code points** (Python `str`). JavaScript slices UTF-16 units, so a future JS consumer must convert for text with emoji.
- Document status is `uploaded` (not `queued`) until the worker starts.

## What was built
- `worker/queue.py` claim (`FOR UPDATE SKIP LOCKED` in a MATERIALIZED CTE, only `ingest_document`), ownership-guarded finish.
- `worker/handlers/ingest_document.py` five-phase pipeline; network/CPU work never holds a transaction; ONE final transaction writes chunks, embeddings, statuses, `corpus_version + 1` and marks the job `succeeded`.
- `ingestion/` normalize (NFC, whitespace, control chars), parsers (pypdf with page/time limits, python-docx incl. tables, text/markdown), recursive chunker with exact offsets, pipeline.
- `providers/embeddings.py` Gemini (`batchEmbedContents`, 768 dims, L2-normalized, bounded in-call retries, key scrubbed from errors) and `fake` (deterministic, **not semantic**, for dev/tests).
- `storage.py` S3 download with size cap and SHA-256 verification; normalized text saved to `parsed/{ws}/{sha}/{parse_version}.txt` and recorded in `documents.parsed_text_key` / `parse_version`.
- Heartbeat thread (updates `jobs.heartbeat_at` every 10 s; nothing reads it until Day 6).

## Behaviour reference
- Soft-deleted document: job `canceled`, no chunks. Deleted *during* processing: the final transaction locks the document row and re-checks, so nothing is written.
- Failure: job `failed` (terminal, no retry yet), `document_index_status` and `documents` get `failed` + a user-safe message (unexpected errors store a generic message; details only in the worker log). A document that another recipe already made `ready` is not flipped to `failed`.
- Re-running a job is idempotent: chunks upserted by `(document, recipe, ordinal)`, chunk ids stay, stale ordinals deleted, vectors of changed text replaced, cache prevents re-embedding.
- Embedding cache key: `(workspace_id, "provider:model:dim", sha256(chunk text))`; identical text inside a document is embedded once.

## Not in Day 5 (by your rules)
No reaper, no retry/backoff, no `chaos_kill_worker.py`, no crash recovery, no graceful-shutdown workflow, no retrieval/HNSW/FTS/RRF. A job whose worker dies stays `running` until Day 6.

## Known limits
- Scanned/image-only PDFs fail ("needs OCR"). Password-protected PDFs fail. AES-encrypted PDFs with an empty password may fail (needs `cryptography`).
- A single enormous PDF page cannot be interrupted mid-page (time limit is checked between pages).
- DOCX: headers, footers, footnotes, nested tables are not extracted. Repeated header/footer removal is not implemented.
- `token_count` is a chars/4 estimate (marked in `chunks.metadata`).
- Whole file is held in memory (upload limit is 100 MB max).
- Gemini provider is tested against a mocked HTTP transport only; I had no key or network to the real API. Run the live check below once.
- Docker image/compose snippet are untested.
