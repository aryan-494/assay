# Day 15: dataset review, freezing and the golden dataset

(Your Day 15 is blueprint Day 16.) The blueprint file was **not attached**; this was built from the request text, the merged Day 14 repo,
its schema and code.

## What was built
- **Migration `0004_dataset_review_and_golden.sql`** (additive; no applied migration was touched). New columns on `eval_datasets`
  (`lineage, version, source_dataset_id, frozen_by, freeze_manifest, snapshot_sha256`, reusing `frozen_at`) and `eval_cases`
  (`revision, reviewed_at, review_checklist, review_note, source_case_id, updated_at`), constraints, unique indexes and the guard triggers.
- **API** `/v1/workspaces/:ws/eval/...` (module `apps/api/src/modules/eval`).
- **Web** Evaluation section under `/[ws]/evaluation` (list, dataset view, case review).
- **Tests**, browser acceptance, mutation runner.

## Design decision: promotion, not in-place freezing
The original synthetic dataset is never frozen or promoted in place. An admin **promotes** it: one transaction creates a NEW `golden`
dataset, copies only human-approved cases and their evidence, and sets `frozen_at`. The source stays open for more review. Versions are per
`lineage` (`<lineage>-v<N>`). Ground truth is stored as quotes plus code-point offsets against a document and parse version, never as chunk ids.

## API
| Method and path | Permission | Notes |
|---|---|---|
| GET `/datasets` | eval:read | counts per status and type, golden descendants |
| GET `/datasets/:id` | eval:read | stats, type distribution, `approvalSnapshot`, generation job and attempts ledger, provenance |
| GET `/datasets/:id/cases` | eval:read | keyset cursor, `limit` 1-100, filters `type`, `status`; unknown filters or forged cursors give 422 |
| GET `/datasets/:id/cases/:caseId` | eval:read | evidence with live status and +-200 code points of context |
| PATCH `.../cases/:caseId` | eval:review | body needs `revision`; question, referenceAnswer, caseType, reviewNote |
| POST `.../approve` `.../reject` `.../reopen` | eval:review | body needs `revision`; approve also needs the checklist |
| POST `/datasets/:id/golden` | eval:freeze | `lineage, approvalSnapshot, expectedApproved, confirm:true`; returns 201 |
| GET `/datasets/:id/export` | eval:read | golden only; headers `ETag`, `X-Content-SHA256` |

Roles: viewer reads, member reviews, admin (and owner) freezes. Other workspaces and non-members get 404. Reviewers appear as ids, never emails.

## Review workflow
- Approve and reject only from `pending`; reopen from approved or rejected to pending. Any material edit (question, answer, type) demotes to pending and
  clears the reviewer; a note-only edit keeps approval. The critic's verdict never approves anything.
- Approve needs a checklist that is literally all `true` (answerable: questionClear, answerCorrect, evidenceValid, typeCorrect; unanswerable: questionClear,
  genuinelyUnanswerable, typeCorrect), a fitting evidence shape (single_hop 1 span, multi_hop 2 or more, unanswerable 0) and every span valid against the current source.
- Approve is three-phase: read, validate spans against storage outside any transaction, then write under locks, re-checking an evidence fingerprint
  (span ids and offsets, plus each document's `parsed_text_key|parse_version|sha`). If the source moved meanwhile: 409 `evidence_changed`.
- Evidence statuses: `valid, document_deleted, document_unavailable, parse_version_changed, out_of_range, text_mismatch, source_unavailable`.
  Offsets are Unicode code points; the stored quote must equal the text at the offsets. Parsed-text reads are capped at 32 MiB.

## Concurrency model
`eval_cases.revision` is bumped by a DB trigger on any real change, whoever writes. Mutations send the revision; mismatch is 409 `stale_revision` with `currentRevision`.
Reviews take the dataset row `FOR SHARE` and the case `FOR UPDATE`. Promotion takes the dataset `FOR UPDATE` and then the approved cases `FOR UPDATE`, re-verifies the
snapshot and fingerprints, and assigns the version under a per-workspace-and-lineage advisory lock. A unique index on `(source_dataset_id, snapshot_sha256)` for golden
datasets means identical concurrent freezes have exactly one winner (`snapshot_already_frozen` for the rest).

## Database-enforced invariants
| SQLSTATE | Meaning |
|---|---|
| EF001 | frozen dataset: no update, delete, insert or move of its cases, evidence or the dataset |
| EF002 | reserved |
| EF003 | a golden case must be approved, with reviewer, time, checklist and `source_case_id` |
| EF004 | approved content cannot be edited in place (including its evidence) |
| EF005 | a case cannot move between datasets or workspaces |
| EF006 | a dataset cannot become golden by UPDATE |
| EF007 | at commit a golden dataset must be frozen with a case count equal to `freeze_manifest.caseCount` |

Workspace hard-delete still cascades: the guards allow deletion once the workspace row is gone. A source dataset with golden descendants cannot be deleted.

## Export
Format `assay.golden` v1: canonical key-sorted JSON; `contentSha256` is the hash of the compact canonical JSON without that field; pretty-printed with a trailing newline.
Contains stable case ids, type, question, answer, evidence (document id, parse version, offsets, text), review (reviewer id, time, checklist), provenance (generator, critic)
and dataset version. The web client verifies the hash before offering the download.

## Procedures
**Generate the real candidate dataset** (Day 14 tooling; live Gemini is opt-in and was NOT run here): set `TESTGEN_ENABLED=true` and the provider key in your own `.env`
(never commit it), then `python -m evalrag_ai.testgen.cli enqueue ...` as in `docs/DAY14.md`. Candidates appear as pending cases in the Evaluation page.

**Review 40-60 cases yourself**: open Evaluation, pick the dataset, work through the queue. For each case read the evidence in its source context, fix the question or
answer if needed (an edit sends it back to pending), tick the checklist honestly, approve or reject. Aim for the 40-60 approved, mixing single_hop, multi_hop and unanswerable.
The freeze dialog warns (does not block) outside that range.

**Freeze and export to `eval/golden/`**: as an admin choose a lineage, type the confirmation and promote. Open the golden dataset and use Export, or:
`curl -H "Authorization: Bearer $TOKEN" -o eval/golden/<lineage>-v1.json "$API/v1/workspaces/$WS/eval/datasets/$GOLDEN/export"` (read `$TOKEN` from an environment variable; never print it).
The file's own `contentSha256` field is the hash of its canonical content (the web client recomputes it); the `X-Content-SHA256` header carries the same value. Commit the file.

**Browser acceptance**: build the web app (`pnpm --filter web build`), make ports 3000 and 4000 free, then
`ASSAY_BROWSER_E2E=1 ASSAY_PLAYWRIGHT_MODULE=<abs path to playwright-core/index.mjs> ASSAY_CHROME_PATH=<chrome> ASSAY_E2E_SHOTS=<dir> node ./node_modules/vitest/vitest.mjs run tests/e2e/day15Browser.test.ts` from `apps/api`.

## Verification (what actually ran, in the build sandbox)
| Check | Result |
|---|---|
| API vitest (full) | 428 passed, 9 skipped (opt-in e2e and live) |
| Web `node --test` | 65 passed |
| `tsc --noEmit` api and web | clean |
| `next build` | completed |
| Python worker suite | 1,463 passed; 4 chaos passed |
| Browser acceptance (Chromium, production build) | passed; screenshots not shipped |
| Mutation | 40 of 40 killed (see MUTATION-DAY15.md) |

## Changes to existing tests
Two Day 14 Python fixtures (`test_testgen_safety.py`) inserted a bare `golden` dataset, which migration 0004 deliberately forbids. They now build a valid one-case golden
(`insert_golden`). One assertion was narrowed from "no cases in the workspace" to "no cases outside the fixture's own golden dataset, and the golden case is untouched". No assertion was removed.

## Limitations (honest)
- No live Gemini was used. No real 40-60 case human review was done and none was faked; **the golden target is not met**, that is your work.
- No API endpoint enqueues generation; it is still the Day 14 CLI.
- The blueprint file was not attached.
- No TRUNCATE guard. A connection with no tenant set cannot see rows under FORCE RLS, so triggers rely on tenant-scoped sessions.
- The export has a content hash but no signature.
- React components have no jsdom tests; they are covered by pure-logic tests and the browser run.
- Approve and freeze cost one object read per document.
- The Python regression was run against the migrated sandbox database; the Day 15 browser run used an in-memory object store.
