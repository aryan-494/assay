-- Migration 0000: initial schema. NEVER edit after it has been applied anywhere; add a new migration instead.
-- Applied by apps/api/src/db/migrate.ts as the owner role.
-- ============================================================
-- EvalRAG schema v1. Requires Postgres 16 and pgvector.
-- ============================================================
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS citext;

CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ------------------------------------------------------------
-- Identity and tenancy
-- ------------------------------------------------------------
CREATE TABLE users (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  email          citext NOT NULL UNIQUE,
  password_hash  text NOT NULL,
  display_name   text NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now(),
  updated_at     timestamptz NOT NULL DEFAULT now(),
  disabled_at    timestamptz
);
CREATE TRIGGER users_updated BEFORE UPDATE ON users
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE refresh_tokens (
  id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id      uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  family_id    uuid NOT NULL,
  token_hash   bytea NOT NULL UNIQUE,
  expires_at   timestamptz NOT NULL,
  revoked_at   timestamptz,
  replaced_by  uuid REFERENCES refresh_tokens(id),
  user_agent   text,
  ip           inet,
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX refresh_tokens_user_idx   ON refresh_tokens (user_id);
CREATE INDEX refresh_tokens_family_idx ON refresh_tokens (family_id);

CREATE TABLE workspaces (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name            text NOT NULL,
  slug            citext NOT NULL UNIQUE,
  created_by      uuid NOT NULL REFERENCES users(id),
  corpus_version  bigint NOT NULL DEFAULT 0,
  settings        jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now(),
  deleted_at      timestamptz
);
CREATE TRIGGER workspaces_updated BEFORE UPDATE ON workspaces
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE workspace_members (
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  user_id       uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  role          text NOT NULL CHECK (role IN ('owner','admin','member','viewer')),
  created_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (workspace_id, user_id)
);
CREATE INDEX workspace_members_user_idx ON workspace_members (user_id);

-- ------------------------------------------------------------
-- Documents, index recipes, chunks, embeddings
-- ------------------------------------------------------------
CREATE TABLE documents (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  uploaded_by      uuid NOT NULL REFERENCES users(id),
  filename         text NOT NULL,
  mime_type        text NOT NULL,
  size_bytes       bigint NOT NULL CHECK (size_bytes > 0),
  content_sha256   bytea NOT NULL CHECK (octet_length(content_sha256) = 32),
  storage_key      text NOT NULL,
  parsed_text_key  text,
  parse_version    text,
  page_count       integer,
  status           text NOT NULL DEFAULT 'uploaded'
                   CHECK (status IN ('uploaded','processing','ready','failed')),
  error            text,
  created_at       timestamptz NOT NULL DEFAULT now(),
  updated_at       timestamptz NOT NULL DEFAULT now(),
  deleted_at       timestamptz
);
CREATE UNIQUE INDEX documents_workspace_sha_uq
  ON documents (workspace_id, content_sha256) WHERE deleted_at IS NULL;
CREATE INDEX documents_workspace_created_idx
  ON documents (workspace_id, created_at DESC);
CREATE TRIGGER documents_updated BEFORE UPDATE ON documents
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- A recipe describing how documents are chunked and embedded.
CREATE TABLE index_configs (
  id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id        uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  name                text NOT NULL,
  chunk_strategy      text NOT NULL CHECK (chunk_strategy IN ('recursive','token')),
  chunk_size          integer NOT NULL CHECK (chunk_size BETWEEN 64 AND 4096),
  chunk_overlap       integer NOT NULL CHECK (chunk_overlap >= 0),
  embedding_provider  text NOT NULL,
  embedding_model     text NOT NULL,
  embedding_dim       integer NOT NULL DEFAULT 768 CHECK (embedding_dim = 768),
  config_hash         bytea NOT NULL,
  is_default          boolean NOT NULL DEFAULT false,
  created_at          timestamptz NOT NULL DEFAULT now(),
  CHECK (chunk_overlap < chunk_size),
  UNIQUE (workspace_id, config_hash)
);
CREATE UNIQUE INDEX index_configs_one_default_uq
  ON index_configs (workspace_id) WHERE is_default;

-- Per (document, index recipe) processing state.
CREATE TABLE document_index_status (
  document_id      uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  index_config_id  uuid NOT NULL REFERENCES index_configs(id) ON DELETE CASCADE,
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  status           text NOT NULL DEFAULT 'queued'
                   CHECK (status IN ('queued','processing','ready','failed')),
  chunk_count      integer NOT NULL DEFAULT 0,
  error            text,
  updated_at       timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (document_id, index_config_id)
);

CREATE TABLE chunks (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  document_id      uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  index_config_id  uuid NOT NULL REFERENCES index_configs(id) ON DELETE CASCADE,
  ordinal          integer NOT NULL,
  content          text NOT NULL,
  content_sha256   bytea NOT NULL,
  token_count      integer NOT NULL,
  char_start       integer NOT NULL,
  char_end         integer NOT NULL,
  page_start       integer,
  page_end         integer,
  metadata         jsonb NOT NULL DEFAULT '{}'::jsonb,
  fts              tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
  created_at       timestamptz NOT NULL DEFAULT now(),
  CHECK (char_end > char_start),
  UNIQUE (document_id, index_config_id, ordinal)
);
CREATE INDEX chunks_fts_idx       ON chunks USING gin (fts);
CREATE INDEX chunks_workspace_idx ON chunks (workspace_id, index_config_id);

CREATE TABLE chunk_embeddings (
  chunk_id         uuid PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  index_config_id  uuid NOT NULL REFERENCES index_configs(id) ON DELETE CASCADE,
  embedding        vector(768) NOT NULL,
  created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX chunk_embeddings_hnsw_idx
  ON chunk_embeddings USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);
CREATE INDEX chunk_embeddings_cfg_idx ON chunk_embeddings (workspace_id, index_config_id);

-- Avoids re-embedding identical text across index recipes and re-uploads.
CREATE TABLE embedding_cache (
  workspace_id    uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  model_key       text NOT NULL,
  content_sha256  bytea NOT NULL,
  embedding       vector(768) NOT NULL,
  created_at      timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (workspace_id, model_key, content_sha256)
);

-- ------------------------------------------------------------
-- Job queue (claimed with FOR UPDATE SKIP LOCKED)
-- Intentionally NOT under RLS: workers claim across tenants,
-- then set the tenant context before touching tenant data.
-- ------------------------------------------------------------
CREATE TABLE jobs (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id  uuid REFERENCES workspaces(id) ON DELETE CASCADE,
  type          text NOT NULL
                CHECK (type IN ('ingest_document','generate_testset','run_eval','reindex')),
  payload       jsonb NOT NULL DEFAULT '{}'::jsonb,
  status        text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued','running','succeeded','failed','dead','canceled')),
  attempts      integer NOT NULL DEFAULT 0,
  max_attempts  integer NOT NULL DEFAULT 5,
  run_after     timestamptz NOT NULL DEFAULT now(),
  locked_by     text,
  locked_at     timestamptz,
  heartbeat_at  timestamptz,
  dedupe_key    text,
  last_error    text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  finished_at   timestamptz
);
CREATE INDEX jobs_claim_idx ON jobs (run_after, created_at) WHERE status = 'queued';
CREATE INDEX jobs_running_idx ON jobs (heartbeat_at) WHERE status = 'running';
CREATE UNIQUE INDEX jobs_dedupe_uq ON jobs (dedupe_key)
  WHERE dedupe_key IS NOT NULL AND status IN ('queued','running');

-- ------------------------------------------------------------
-- Chat
-- ------------------------------------------------------------
CREATE TABLE conversations (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  created_by    uuid NOT NULL REFERENCES users(id),
  title         text NOT NULL DEFAULT 'New conversation',
  created_at    timestamptz NOT NULL DEFAULT now(),
  updated_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX conversations_ws_idx ON conversations (workspace_id, updated_at DESC);
CREATE TRIGGER conversations_updated BEFORE UPDATE ON conversations
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- User message ids are generated by the client, so retries are idempotent.
CREATE TABLE messages (
  id               uuid PRIMARY KEY,
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  conversation_id  uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role             text NOT NULL CHECK (role IN ('user','assistant','system')),
  content          text NOT NULL DEFAULT '',
  status           text NOT NULL DEFAULT 'complete'
                   CHECK (status IN ('pending','streaming','complete','failed','refused')),
  created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_conv_idx ON messages (conversation_id, created_at);

CREATE TABLE message_citations (
  message_id    uuid NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  ordinal       integer NOT NULL,
  chunk_id      uuid REFERENCES chunks(id) ON DELETE SET NULL,
  document_id   uuid REFERENCES documents(id) ON DELETE SET NULL,
  filename      text NOT NULL,
  page_start    integer,
  snippet       text NOT NULL,
  score         real,
  PRIMARY KEY (message_id, ordinal)
);

CREATE TABLE message_feedback (
  message_id    uuid NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  user_id       uuid NOT NULL REFERENCES users(id),
  rating        smallint NOT NULL CHECK (rating IN (-1, 1)),
  comment       text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (message_id, user_id)
);

-- ------------------------------------------------------------
-- Runs, traces, spend
-- ------------------------------------------------------------
CREATE TABLE query_runs (
  id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id        uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  source              text NOT NULL CHECK (source IN ('chat','eval')),
  conversation_id     uuid REFERENCES conversations(id) ON DELETE SET NULL,
  message_id          uuid REFERENCES messages(id) ON DELETE SET NULL,
  index_config_id     uuid NOT NULL REFERENCES index_configs(id),
  pipeline_config     jsonb NOT NULL,
  question            text NOT NULL,
  answer              text,
  status              text NOT NULL DEFAULT 'running'
                      CHECK (status IN ('running','succeeded','failed')),
  cache_hit           text NOT NULL DEFAULT 'none'
                      CHECK (cache_hit IN ('none','exact','semantic')),
  refused             boolean NOT NULL DEFAULT false,
  retrieval_retries   integer NOT NULL DEFAULT 0,
  regenerations       integer NOT NULL DEFAULT 0,
  grounded            boolean,
  latency_ms          integer,
  input_tokens        integer NOT NULL DEFAULT 0,
  output_tokens       integer NOT NULL DEFAULT 0,
  cost_usd            numeric(12,6) NOT NULL DEFAULT 0,
  error               text,
  created_at          timestamptz NOT NULL DEFAULT now(),
  finished_at         timestamptz
);
CREATE INDEX query_runs_ws_idx ON query_runs (workspace_id, created_at DESC);
CREATE INDEX query_runs_msg_idx ON query_runs (message_id);

CREATE TABLE run_steps (
  id            bigserial PRIMARY KEY,
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  run_id        uuid NOT NULL REFERENCES query_runs(id) ON DELETE CASCADE,
  step_index    integer NOT NULL,
  node          text NOT NULL,
  status        text NOT NULL CHECK (status IN ('ok','error','skipped')),
  input         jsonb,
  output        jsonb,
  duration_ms   integer,
  started_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (run_id, step_index)
);

CREATE TABLE llm_calls (
  id                bigserial PRIMARY KEY,
  workspace_id      uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  run_id            uuid REFERENCES query_runs(id) ON DELETE CASCADE,
  job_id            uuid REFERENCES jobs(id) ON DELETE SET NULL,
  purpose           text NOT NULL
                    CHECK (purpose IN ('classify','rewrite','grade','generate','verify',
                                       'embed','rerank','judge','testgen')),
  provider          text NOT NULL,
  model             text NOT NULL,
  input_tokens      integer NOT NULL DEFAULT 0,
  output_tokens     integer NOT NULL DEFAULT 0,
  latency_ms        integer,
  cost_usd          numeric(12,6) NOT NULL DEFAULT 0,
  price_known       boolean NOT NULL DEFAULT true,
  created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX llm_calls_ws_idx  ON llm_calls (workspace_id, created_at DESC);
CREATE INDEX llm_calls_run_idx ON llm_calls (run_id);

-- Global (not tenant-specific). Copy values from provider pricing pages and record the date.
CREATE TABLE model_prices (
  provider        text NOT NULL,
  model           text NOT NULL,
  kind            text NOT NULL CHECK (kind IN ('input','output','embedding')),
  usd_per_1m      numeric(12,6) NOT NULL,
  effective_from  date NOT NULL,
  source_url      text,
  PRIMARY KEY (provider, model, kind, effective_from)
);

CREATE TABLE semantic_cache (
  id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id        uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  index_config_id     uuid NOT NULL REFERENCES index_configs(id) ON DELETE CASCADE,
  corpus_version      bigint NOT NULL,
  config_hash         bytea NOT NULL,
  question            text NOT NULL,
  question_embedding  vector(768) NOT NULL,
  answer              text NOT NULL,
  citations           jsonb NOT NULL,
  hit_count           integer NOT NULL DEFAULT 0,
  created_at          timestamptz NOT NULL DEFAULT now(),
  expires_at          timestamptz NOT NULL
);
CREATE INDEX semantic_cache_lookup_idx
  ON semantic_cache (workspace_id, index_config_id, corpus_version, config_hash);
CREATE INDEX semantic_cache_hnsw_idx
  ON semantic_cache USING hnsw (question_embedding vector_cosine_ops);

-- ------------------------------------------------------------
-- Evaluation
-- ------------------------------------------------------------
CREATE TABLE eval_datasets (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  name          text NOT NULL,
  description   text,
  kind          text NOT NULL CHECK (kind IN ('synthetic','golden','mined')),
  created_by    uuid NOT NULL REFERENCES users(id),
  frozen_at     timestamptz,
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (workspace_id, name)
);

CREATE TABLE eval_cases (
  id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id      uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  dataset_id        uuid NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
  case_type         text NOT NULL
                    CHECK (case_type IN ('single_hop','multi_hop','unanswerable')),
  question          text NOT NULL,
  reference_answer  text,
  review_status     text NOT NULL DEFAULT 'pending'
                    CHECK (review_status IN ('pending','approved','rejected')),
  reviewed_by       uuid REFERENCES users(id),
  source_message_id uuid REFERENCES messages(id) ON DELETE SET NULL,
  created_at        timestamptz NOT NULL DEFAULT now(),
  CHECK (case_type = 'unanswerable' OR reference_answer IS NOT NULL)
);
CREATE INDEX eval_cases_dataset_idx ON eval_cases (dataset_id, review_status);

-- Ground truth as spans of the parsed document text (independent of chunking).
CREATE TABLE eval_case_evidence (
  id            bigserial PRIMARY KEY,
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  case_id       uuid NOT NULL REFERENCES eval_cases(id) ON DELETE CASCADE,
  document_id   uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  parse_version text NOT NULL,
  char_start    integer NOT NULL,
  char_end      integer NOT NULL,
  evidence_text text NOT NULL,
  CHECK (char_end > char_start)
);
CREATE INDEX eval_case_evidence_case_idx ON eval_case_evidence (case_id);

CREATE TABLE experiments (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id  uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  dataset_id    uuid NOT NULL REFERENCES eval_datasets(id),
  name          text NOT NULL,
  search_space  jsonb NOT NULL,
  status        text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued','stage1','stage2','done','failed')),
  created_by    uuid NOT NULL REFERENCES users(id),
  created_at    timestamptz NOT NULL DEFAULT now(),
  finished_at   timestamptz
);

CREATE TABLE eval_runs (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  dataset_id       uuid NOT NULL REFERENCES eval_datasets(id),
  experiment_id    uuid REFERENCES experiments(id) ON DELETE SET NULL,
  index_config_id  uuid NOT NULL REFERENCES index_configs(id),
  pipeline_config  jsonb NOT NULL,
  stage            text NOT NULL DEFAULT 'full' CHECK (stage IN ('retrieval','full')),
  trigger          text NOT NULL CHECK (trigger IN ('manual','ci','benchmark')),
  git_sha          text,
  generator_model  text,
  judge_model      text,
  status           text NOT NULL DEFAULT 'queued'
                   CHECK (status IN ('queued','running','succeeded','failed')),
  summary          jsonb,
  thresholds       jsonb,
  baseline_run_id  uuid REFERENCES eval_runs(id),
  passed           boolean,
  total_cost_usd   numeric(12,6) NOT NULL DEFAULT 0,
  started_at       timestamptz,
  finished_at      timestamptz,
  created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX eval_runs_ws_idx ON eval_runs (workspace_id, created_at DESC);

CREATE TABLE eval_case_results (
  id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  workspace_id        uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  eval_run_id         uuid NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
  eval_case_id        uuid NOT NULL REFERENCES eval_cases(id) ON DELETE CASCADE,
  query_run_id        uuid REFERENCES query_runs(id) ON DELETE SET NULL,
  retrieved           jsonb NOT NULL DEFAULT '[]'::jsonb,
  hit_at_k            boolean,
  recall_at_k         real,
  mrr                 real,
  ndcg_at_k           real,
  faithfulness        real,
  answer_relevancy    real,
  answer_correctness  real,
  refused             boolean,
  refusal_correct     boolean,
  judge_rationale     jsonb,
  latency_ms          integer,
  cost_usd            numeric(12,6) NOT NULL DEFAULT 0,
  UNIQUE (eval_run_id, eval_case_id)
);

-- Human labels used to calibrate the LLM judge.
CREATE TABLE judge_labels (
  id                   bigserial PRIMARY KEY,
  workspace_id         uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  eval_case_result_id  uuid NOT NULL REFERENCES eval_case_results(id) ON DELETE CASCADE,
  metric               text NOT NULL CHECK (metric IN ('faithfulness','answer_correctness')),
  human_label          real NOT NULL,
  judge_label          real NOT NULL,
  labeled_by           uuid NOT NULL REFERENCES users(id),
  created_at           timestamptz NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------
-- Cross-cutting
-- ------------------------------------------------------------
CREATE TABLE idempotency_keys (
  workspace_id     uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  key              text NOT NULL,
  request_hash     bytea NOT NULL,
  response_status  integer,
  response_body    jsonb,
  created_at       timestamptz NOT NULL DEFAULT now(),
  expires_at       timestamptz NOT NULL,
  PRIMARY KEY (workspace_id, key)
);

CREATE TABLE audit_log (
  id             bigserial PRIMARY KEY,
  workspace_id   uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  actor_user_id  uuid REFERENCES users(id),
  action         text NOT NULL,
  entity_type    text NOT NULL,
  entity_id      text,
  metadata       jsonb NOT NULL DEFAULT '{}'::jsonb,
  ip             inet,
  created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX audit_log_ws_idx ON audit_log (workspace_id, created_at DESC);

-- ------------------------------------------------------------
-- Row-Level Security (defence in depth). The API sets
-- app.workspace_id with set_config(..., true) per transaction.
-- ------------------------------------------------------------
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY[
    'documents','index_configs','document_index_status','chunks','chunk_embeddings',
    'embedding_cache','conversations','messages','message_citations','message_feedback',
    'query_runs','run_steps','llm_calls','semantic_cache','eval_datasets','eval_cases',
    'eval_case_evidence','experiments','eval_runs','eval_case_results','judge_labels',
    'idempotency_keys','audit_log'
  ]
  LOOP
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
    EXECUTE format(
      'CREATE POLICY tenant_isolation ON %I
         USING (workspace_id = NULLIF(current_setting(''app.workspace_id'', true), '''')::uuid)
         WITH CHECK (workspace_id = NULLIF(current_setting(''app.workspace_id'', true), '''')::uuid)',
      t);
  END LOOP;
END $$;

-- ------------------------------------------------------------
-- Reporting views (security_invoker so RLS still applies to the caller)
-- ------------------------------------------------------------
CREATE VIEW v_usage_daily WITH (security_invoker = true) AS
SELECT
  workspace_id,
  date_trunc('day', created_at)                                   AS day,
  count(*)                                                        AS queries,
  sum(cost_usd)                                                   AS total_cost_usd,
  round(1000 * sum(cost_usd) / NULLIF(count(*), 0), 4)            AS cost_per_1k_queries_usd,
  avg((cache_hit <> 'none')::int)                                 AS cache_hit_rate,
  avg(refused::int)                                               AS refusal_rate,
  percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms)        AS p50_latency_ms,
  percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)        AS p95_latency_ms
FROM query_runs
WHERE source = 'chat' AND status = 'succeeded'
GROUP BY workspace_id, date_trunc('day', created_at);
