# Day 15 mutation testing

`python scripts/mutation_day15.py` makes one deliberate change to production code at a time (removes a check, flips a rule), runs the
protecting tests and expects them to fail. Files are restored in `finally`. SQL mutations are applied to a throw-away copy
(`CREATE DATABASE ... TEMPLATE`) of the migrated database, never your real one.

Run: `export ASSAY_MUT_ADMIN_URL=postgresql://<superuser>@.../postgres` (needed only for the SQL group; the owner role cannot create databases),
source your DB env (`DATABASE_URL`), then `python scripts/mutation_day15.py` (`--list`, `--only a,b`, `--group api|sql|web`).

## Result (run in the build sandbox)

**40 mutations: 40 killed, 0 survived**, plus 1 documented survivor that is excluded from the runner.

| Group | Count | What is mutated |
|---|---|---|
| API (service, golden, canonical, RBAC) | 24 | revision checks, both locks, pending-only transitions, checklist, evidence shape and validity at approve and freeze, evidence fingerprint re-check, demote-on-material-edit, duplicate questions, snapshot and count checks, canonical key sort, manifest document order, permission levels |
| SQL triggers | 13 | frozen update/insert/delete of cases, evidence and datasets, pinned cases, in-place edit of approved cases, golden requires approved, revision bump, golden only via promotion, golden complete at commit |
| Web logic | 4 | checklist payload guard, export hash verification, freeze role gate, freeze needs approved cases |

Redundant layers (a check done before and again under a lock) are mutated **together** (`approve-requires-pending`,
`freeze-snapshot-both`, `freeze-expected-count`), because removing one layer alone is correctly absorbed by the other. Each layer that can
fail independently has its own test (`evalRaces.test.ts` changes the world between the evidence check and the write via a storage hook).

## Gaps found and closed by this exercise
The first run left 9 survivors. Closed with new tests: evidence changing between check and write (approve and freeze), a review change
racing a freeze, an approved count mismatch with a correct snapshot, a case approved through SQL whose evidence does not fit its type,
and the stable order of documents in the manifest and export.

## Known survivor (not hidden)
`dataset-share-lock`: removing `FOR SHARE` on the dataset row during review is not detectable by any test. Every interleaving it guards is
already refused by the case `FOR UPDATE` lock, the snapshot re-check under the freeze lock, and trigger EF001. It is kept as
defence in depth. The mutation is left as a comment in `scripts/mutation_day15.py`.

## Limits of this evidence
Mutation testing covers the safeguards listed above, not every line. The web React components are covered by the browser acceptance
test, not by mutation.
