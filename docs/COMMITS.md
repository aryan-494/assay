# Suggested milestones and commits (run the listed command before each commit)

1. `feat(ai): scaffold worker package, settings and tenant helpers`
   files: apps/ai/pyproject.toml, src/evalrag_ai/{__init__,core/*,db/*}  ·  verify: `python -c "import evalrag_ai.core.config"`; `pytest tests/unit/test_config.py`
2. `feat(ai): add job claiming with SKIP LOCKED`
   files: worker/queue.py, tests/conftest.py, tests/helpers/env.py, tests/integration/test_claim.py  ·  verify: `pytest tests/integration/test_claim.py`
3. `feat(ai): parse and normalize pdf, docx, markdown and txt`
   files: ingestion/{errors,normalize}.py, ingestion/parsers/*, tests/helpers/files.py, tests/unit/test_{normalize,parsers}.py  ·  verify: `pytest tests/unit/test_normalize.py tests/unit/test_parsers.py`
4. `feat(ai): add offset-preserving recursive chunker`
   files: ingestion/chunkers.py, ingestion/pipeline.py, tests/unit/test_{chunkers,pipeline}.py  ·  verify: `pytest tests/unit/test_chunkers.py tests/unit/test_pipeline.py`
5. `feat(ai): add embedding providers and S3 storage`
   files: providers/embeddings.py, storage.py, tests/unit/test_embeddings.py  ·  verify: `pytest tests/unit`
6. `feat(ai): ingest_document handler with atomic persistence`
   files: worker/handlers/ingest_document.py, worker/{heartbeat,main}.py, tests/integration/test_{ingest,worker_loop}.py  ·  verify: `pytest`
7. `test(ai): end-to-end ingest check and docs`
   files: scripts/e2e_ingest.py, Dockerfile.worker, docs/DAY5.md  ·  verify: `python scripts/e2e_ingest.py`
Never commit `.env`. `__pycache__` and `.pytest_cache` belong in .gitignore.


---

# Day 14 commits (Conventional Commits, in this order; branch `feat/day14-testset-generation`)

Each commit is a patch in `patches/` that applies on top of the previous one. Tests are committed after the code they cover (commits 11 to 13); commits 1 to 10 were each checked with `python -m compileall` / imports, and the whole series with the full suites. Run from the repo root.

1. `feat(db): add testgen_attempts and eval_cases.generation (migration 0003)`
   files: apps/api/src/db/migrations/0003_testset_generation.sql, apps/api/src/db/schema/tables.ts  ·  verify: `pnpm db:migrate && pnpm db:check` (31 tables, 314 columns)
2. `feat(ai): add validated generation parameters, settings, errors and versioned prompts`
   files: testgen/{__init__,errors,params,settings,prompts}.py, testgen/prompts/v1/*.md  ·  verify: `python -c "import evalrag_ai.testgen.params, evalrag_ai.testgen.prompts"`
3. `feat(ai): add strict critic and generator parsers and deterministic question filters`
   files: testgen/{schemas,checks}.py  ·  verify: import
4. `feat(ai): ground model quotes to exact, unambiguous document character spans`
   files: testgen/grounding.py  ·  verify: import
5. `feat(ai): add stratified sampling and exact plus semantic question de-duplication`
   files: testgen/{sampling,dedup}.py  ·  verify: import
6. `feat(ai): add bounded strict JSON model calls with repair and a per-job call ledger`
   files: testgen/llmcall.py  ·  verify: import
7. `feat(ai): add tenant-scoped persistence for generated cases and a bounded object read`
   files: testgen/store.py, storage.py  ·  verify: import
8. `feat(ai): add the candidate generation loop`
   files: testgen/generator.py  ·  verify: import
9. `feat(ai): add the generate_testset job handler, opt-in worker wiring and idempotent enqueue`
   files: testgen/{handler,enqueue}.py, worker/main.py, worker/handlers/ingest_document.py  ·  verify: `pytest tests/integration/test_worker_loop.py`
10. `feat(ai): add operator CLI and opt-in live acceptance script`
    files: testgen/cli.py, tests/manual/testgen_live.py  ·  verify: `python -m evalrag_ai.testgen.cli --help`
11. `test(ai): add unit tests for parameters, parsers, grounding, sampling, dedup and the repair loop`
    files: tests/unit/test_testgen_unit.py  ·  verify: `pytest tests/unit/test_testgen_unit.py` (176)
12. `test(ai): add job, safety, isolation, recovery and CLI integration tests with a scripted model`
    files: tests/helpers/testgen_env.py, tests/integration/test_testgen_{job,safety,cli}.py  ·  verify: `pytest tests/integration/test_testgen_*.py` (74)
13. `test: add Day 14 mutation runner`
    files: scripts/mutation_day14.py  ·  verify: `python scripts/mutation_day14.py --list`
14. `docs: add Day 14 design, mutation results and configuration`
    files: docs/{DAY14,MUTATION-DAY14,COMMITS}.md, .env.example
Never commit `.env` or `node_modules`.

---

# Day 15 commit plan (dataset review, freezing, golden export)

Apply the patches in `Day15-Implementation-Pack/patches/` in order with `git apply`; each is one conventional commit.

1. `feat(db): add review, revision and golden-provenance columns with DB-enforced freeze invariants` (migration 0004, schema/tables.ts)
2. `feat(api): add eval permissions, bounded object read and pg error helper` (permissions.ts, storage.ts, db/errors.ts)
3. `feat(api): add canonical JSON, schemas and evidence inspection for dataset review` (eval.canonical/schemas/evidence)
4. `feat(api): add review service with optimistic concurrency and tenant-scoped reads` (eval.repo, eval.service)
5. `feat(api): add golden promotion, export and routes` (eval.golden, eval.routes, app.ts)
6. `test(api): add unit, integration, race and invariant tests for review and freeze` (helpers, tests)
7. `feat(web): add strict eval contract, logic, client methods and cache keys`
8. `feat(web): add evaluation list, dataset view, case review and navigation`
9. `test(web): add evaluation logic and client tests`
10. `test(e2e): add opt-in Chromium acceptance for the review and freeze flow`
11. `test: add Day 15 mutation runner and adapt two Day 14 fixtures to golden provenance`
12. `docs: add Day 15 design, mutation results and commit plan`
