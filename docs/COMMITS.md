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
