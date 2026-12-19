-- Schema smoke test. Run as the APP role (evalrag_app), so row-level security applies.
-- Everything happens inside one transaction that is rolled back at the end: the database stays clean.
-- Each check raises an exception on failure, so `psql -v ON_ERROR_STOP=1` exits non-zero.
\set ON_ERROR_STOP on
BEGIN;

DO $$
DECLARE
  u uuid := gen_random_uuid();  wa uuid := gen_random_uuid();  wb uuid := gen_random_uuid();
  cfg_a uuid := gen_random_uuid();  doc_a uuid := gen_random_uuid();  chunk_a uuid := gen_random_uuid();
  sha bytea := decode(repeat('ab', 32), 'hex');
  n int; claimed uuid;
BEGIN
  -- Identity tables are not under RLS (membership must be readable before a tenant is chosen).
  INSERT INTO users (id, email, password_hash, display_name) VALUES (u, 'smoke@example.com', 'x', 'Smoke');
  INSERT INTO workspaces (id, name, slug, created_by) VALUES (wa, 'A', 'smoke-a', u), (wb, 'B', 'smoke-b', u);

  -- ===== Tenant A =====
  PERFORM set_config('app.workspace_id', wa::text, true);
  INSERT INTO index_configs (id, workspace_id, name, chunk_strategy, chunk_size, chunk_overlap,
                             embedding_provider, embedding_model, config_hash, is_default)
    VALUES (cfg_a, wa, 'default', 'recursive', 512, 64, 'local', 'bge-base', decode(repeat('01',32),'hex'), true);
  INSERT INTO documents (id, workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key)
    VALUES (doc_a, wa, u, 'a.pdf', 'application/pdf', 10, sha, 'k');
  INSERT INTO chunks (id, workspace_id, document_id, index_config_id, ordinal, content, content_sha256,
                      token_count, char_start, char_end)
    VALUES (chunk_a, wa, doc_a, cfg_a, 0, 'Postgres supports vector similarity search with pgvector.', sha, 9, 0, 57);
  INSERT INTO chunk_embeddings (chunk_id, workspace_id, index_config_id, embedding)
    VALUES (chunk_a, wa, cfg_a, ('[' || array_to_string(array_fill(0.1::float8, ARRAY[768]), ',') || ']')::vector);
  RAISE NOTICE 'PASS tenant A can insert its own rows (documents, chunks, embeddings)';

  -- dedupe: same content hash in the same workspace is rejected, ON CONFLICT DO NOTHING returns no row
  BEGIN
    INSERT INTO documents (workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key)
      VALUES (wa, u, 'dup.pdf', 'application/pdf', 10, sha, 'k2');
    RAISE EXCEPTION 'FAIL duplicate document was accepted';
  EXCEPTION WHEN unique_violation THEN
    RAISE NOTICE 'PASS duplicate content hash in one workspace is rejected';
  END;
  WITH ins AS (
    INSERT INTO documents (workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key)
    VALUES (wa, u, 'dup.pdf', 'application/pdf', 10, sha, 'k2')
    ON CONFLICT (workspace_id, content_sha256) WHERE deleted_at IS NULL DO NOTHING RETURNING id)
  SELECT count(*) INTO n FROM ins;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL ON CONFLICT DO NOTHING inserted a row'; END IF;
  RAISE NOTICE 'PASS ON CONFLICT DO NOTHING returns zero rows for a duplicate';

  -- generated tsvector + full-text query
  SELECT count(*) INTO n FROM chunks WHERE fts @@ websearch_to_tsquery('english', 'vector similarity');
  IF n <> 1 THEN RAISE EXCEPTION 'FAIL full-text search returned % rows', n; END IF;
  RAISE NOTICE 'PASS generated tsvector column and websearch_to_tsquery work';

  -- vector nearest neighbour
  SELECT count(*) INTO n FROM (
    SELECT chunk_id FROM chunk_embeddings
    ORDER BY embedding <=> ('[' || array_to_string(array_fill(0.1::float8, ARRAY[768]), ',') || ']')::vector LIMIT 5) q;
  IF n <> 1 THEN RAISE EXCEPTION 'FAIL vector search returned % rows', n; END IF;
  RAISE NOTICE 'PASS pgvector cosine search works';

  -- ===== Tenant B must see nothing of tenant A =====
  PERFORM set_config('app.workspace_id', wb::text, true);
  SELECT (SELECT count(*) FROM documents) + (SELECT count(*) FROM chunks) + (SELECT count(*) FROM chunk_embeddings)
       + (SELECT count(*) FROM index_configs) INTO n;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL tenant B can see % foreign rows', n; END IF;
  RAISE NOTICE 'PASS tenant B sees 0 rows of tenant A';

  -- tenant B cannot WRITE rows that belong to tenant A (WITH CHECK)
  BEGIN
    INSERT INTO documents (workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key)
      VALUES (wa, u, 'x.pdf', 'application/pdf', 1, decode(repeat('cd',32),'hex'), 'k3');
    RAISE EXCEPTION 'FAIL tenant B wrote into tenant A';
  EXCEPTION WHEN insufficient_privilege THEN
    RAISE NOTICE 'PASS tenant B cannot insert rows for tenant A (RLS WITH CHECK)';
  END;

  -- tenant B cannot update or delete tenant A rows (they are invisible, so 0 rows affected)
  UPDATE documents SET filename = 'hacked' WHERE id = doc_a;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL tenant B updated tenant A rows'; END IF;
  DELETE FROM documents WHERE id = doc_a;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL tenant B deleted tenant A rows'; END IF;
  RAISE NOTICE 'PASS tenant B cannot update or delete tenant A rows';

  -- no tenant context at all => no rows (fail closed)
  PERFORM set_config('app.workspace_id', '', true);
  SELECT count(*) INTO n FROM documents;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL rows visible without tenant context'; END IF;
  RAISE NOTICE 'PASS no tenant context => zero rows (fails closed)';

  -- ===== Reporting view respects RLS (security_invoker) =====
  PERFORM set_config('app.workspace_id', wa::text, true);
  INSERT INTO query_runs (workspace_id, source, index_config_id, pipeline_config, question, status, latency_ms, cost_usd)
    VALUES (wa, 'chat', cfg_a, '{}', 'q1', 'succeeded', 100, 0.002), (wa, 'chat', cfg_a, '{}', 'q2', 'succeeded', 300, 0.004);
  SELECT queries INTO n FROM v_usage_daily;
  IF n <> 2 THEN RAISE EXCEPTION 'FAIL usage view shows % queries for A', n; END IF;
  PERFORM set_config('app.workspace_id', wb::text, true);
  SELECT count(*) INTO n FROM v_usage_daily;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL usage view leaks across tenants'; END IF;
  RAISE NOTICE 'PASS v_usage_daily is tenant-scoped';

  -- ===== Job queue: SKIP LOCKED claim, dedupe key =====
  INSERT INTO jobs (workspace_id, type, dedupe_key) VALUES (wa, 'ingest_document', 'ingest:1'), (wa, 'ingest_document', 'ingest:2');
  BEGIN
    INSERT INTO jobs (workspace_id, type, dedupe_key) VALUES (wa, 'ingest_document', 'ingest:1');
    RAISE EXCEPTION 'FAIL duplicate active job accepted';
  EXCEPTION WHEN unique_violation THEN
    RAISE NOTICE 'PASS an active job with the same dedupe_key is rejected';
  END;
  UPDATE jobs SET status='running', locked_by='w1', locked_at=now(), heartbeat_at=now(), attempts=attempts+1
  WHERE id = (SELECT id FROM jobs WHERE status='queued' AND run_after <= now() ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1)
  RETURNING id INTO claimed;
  IF claimed IS NULL THEN RAISE EXCEPTION 'FAIL claim query returned nothing'; END IF;
  RAISE NOTICE 'PASS claim query takes one queued job';
END $$;

ROLLBACK;
\echo 'ALL SMOKE CHECKS PASSED'
