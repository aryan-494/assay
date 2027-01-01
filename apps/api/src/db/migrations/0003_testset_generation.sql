-- Day 14: provenance for generated evaluation cases, and a per-candidate attempt ledger.
-- Additive only: one nullable column, one partial unique index, one new table. No existing row changes.

-- Provenance of a generated case (job, models, prompt version, critic verdicts, nearest-neighbour similarity,
-- recipe and corpus version). NULL for cases that were not generated (golden, mined).
ALTER TABLE eval_cases
  ADD COLUMN generation jsonb CHECK (generation IS NULL OR jsonb_typeof(generation) = 'object');

-- Exact-duplicate questions cannot coexist in one dataset, even under concurrent generators.
CREATE UNIQUE INDEX eval_cases_dataset_qkey_uq
  ON eval_cases (dataset_id, (generation ->> 'questionKey'))
  WHERE generation ? 'questionKey';

-- One row per candidate the generator finished with. Lets a retried or recovered job skip what is already decided
-- (no repeated model spend) and gives an honest rejection breakdown for the run.
CREATE TABLE testgen_attempts (
  workspace_id   uuid NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  dataset_id     uuid NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
  candidate_key  text NOT NULL CHECK (candidate_key ~ '^[0-9a-f]{64}$'),
  case_type      text NOT NULL CHECK (case_type IN ('single_hop','multi_hop','unanswerable')),
  outcome        text NOT NULL CHECK (outcome IN ('accepted','rejected')),
  reason         text CHECK (reason ~ '^[a-z][a-z0-9_]{0,63}$'),
  case_id        uuid REFERENCES eval_cases(id) ON DELETE SET NULL,
  job_id         uuid REFERENCES jobs(id) ON DELETE SET NULL,
  created_at     timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (dataset_id, candidate_key),
  CHECK ((outcome = 'accepted') = (reason IS NULL))
);
CREATE INDEX testgen_attempts_workspace_idx ON testgen_attempts (workspace_id, dataset_id, outcome);

ALTER TABLE testgen_attempts ENABLE ROW LEVEL SECURITY;
ALTER TABLE testgen_attempts FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON testgen_attempts
  USING (workspace_id = NULLIF(current_setting('app.workspace_id', true), '')::uuid)
  WITH CHECK (workspace_id = NULLIF(current_setting('app.workspace_id', true), '')::uuid);
