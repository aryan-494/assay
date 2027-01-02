-- Day 15: human review workflow and immutable golden datasets.
-- Additive: new nullable/defaulted columns, new indexes, new trigger functions. No existing row changes.
-- Invariants live here (not only in the API) so the worker, psql and future code paths cannot bypass them.
-- Custom SQLSTATEs: EF001 dataset_frozen, EF002 review_integrity, EF003 golden_requires_reviewed_approved,
--                   EF004 material_edit_requires_review, EF005 case_is_pinned, EF006 golden_only_via_promotion,
--                   EF007 golden_incomplete.

-- ------------------------------------------------------------ datasets: lineage, version, freeze provenance
ALTER TABLE eval_datasets
  ADD COLUMN lineage           text CHECK (lineage IS NULL OR lineage ~ '^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$'),
  ADD COLUMN version           integer CHECK (version IS NULL OR version >= 1),
  ADD COLUMN source_dataset_id uuid REFERENCES eval_datasets(id),   -- NO ACTION on purpose: a source with golden descendants cannot be deleted
  ADD COLUMN frozen_by         uuid REFERENCES users(id),
  ADD COLUMN freeze_manifest   jsonb CHECK (freeze_manifest IS NULL OR jsonb_typeof(freeze_manifest) = 'object'),
  ADD COLUMN snapshot_sha256   text CHECK (snapshot_sha256 IS NULL OR snapshot_sha256 ~ '^[0-9a-f]{64}$');

ALTER TABLE eval_datasets ADD CONSTRAINT eval_datasets_golden_provenance_ck CHECK (
  kind <> 'golden' OR (
    lineage IS NOT NULL AND version IS NOT NULL AND source_dataset_id IS NOT NULL AND frozen_by IS NOT NULL
    AND freeze_manifest IS NOT NULL AND snapshot_sha256 IS NOT NULL
    AND (freeze_manifest ->> 'caseCount') ~ '^[0-9]+$'));

CREATE UNIQUE INDEX eval_datasets_golden_version_uq ON eval_datasets (workspace_id, lineage, version) WHERE kind = 'golden';
-- The same approved snapshot of the same source can be frozen once: concurrent identical freezes cannot both win.
CREATE UNIQUE INDEX eval_datasets_golden_snapshot_uq ON eval_datasets (source_dataset_id, snapshot_sha256) WHERE kind = 'golden';

-- ------------------------------------------------------------ cases: review state, optimistic concurrency
ALTER TABLE eval_cases
  ADD COLUMN revision         integer NOT NULL DEFAULT 1 CHECK (revision >= 1),
  ADD COLUMN reviewed_at      timestamptz,
  ADD COLUMN review_checklist jsonb CHECK (review_checklist IS NULL OR jsonb_typeof(review_checklist) = 'object'),
  ADD COLUMN review_note      text CHECK (review_note IS NULL OR char_length(review_note) <= 1000),
  ADD COLUMN source_case_id   uuid,                                  -- golden copy -> original candidate (no FK: the original may vanish)
  ADD COLUMN updated_at       timestamptz NOT NULL DEFAULT now();

ALTER TABLE eval_cases ADD CONSTRAINT eval_cases_review_consistency_ck CHECK (
     (review_status = 'pending'  AND reviewed_by IS NULL AND reviewed_at IS NULL AND review_checklist IS NULL)
  OR (review_status = 'rejected' AND reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL)
  OR (review_status = 'approved' AND reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL AND review_checklist IS NOT NULL));

CREATE INDEX eval_cases_dataset_order_idx ON eval_cases (dataset_id, created_at, id);

-- ------------------------------------------------------------ helpers
CREATE FUNCTION eval_dataset_is_frozen(p_dataset uuid) RETURNS boolean
LANGUAGE sql STABLE AS $$ SELECT EXISTS (SELECT 1 FROM eval_datasets WHERE id = p_dataset AND frozen_at IS NOT NULL) $$;

-- ------------------------------------------------------------ eval_cases guard
CREATE FUNCTION eval_cases_guard() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE k text;
BEGIN
  IF TG_OP = 'DELETE' THEN
    -- Tenant cleanup: once the workspace row is gone, its cascade may remove frozen data in any order.
    IF eval_dataset_is_frozen(OLD.dataset_id) AND EXISTS (SELECT 1 FROM workspaces WHERE id = OLD.workspace_id) THEN
      RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001';
    END IF;
    RETURN OLD;
  END IF;
  IF TG_OP = 'UPDATE' AND eval_dataset_is_frozen(OLD.dataset_id) THEN
    RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001';
  END IF;

  IF eval_dataset_is_frozen(NEW.dataset_id) THEN
    RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001';
  END IF;

  IF TG_OP = 'UPDATE' THEN
    IF NEW.dataset_id <> OLD.dataset_id OR NEW.workspace_id <> OLD.workspace_id THEN
      RAISE EXCEPTION 'case_is_pinned' USING ERRCODE = 'EF005';
    END IF;
    IF OLD.review_status = 'approved' AND NEW.review_status = 'approved'
       AND (NEW.question, NEW.reference_answer, NEW.case_type) IS DISTINCT FROM (OLD.question, OLD.reference_answer, OLD.case_type) THEN
      RAISE EXCEPTION 'material_edit_requires_review' USING ERRCODE = 'EF004';
    END IF;
  END IF;

  SELECT kind INTO k FROM eval_datasets WHERE id = NEW.dataset_id;
  IF k = 'golden' AND (NEW.review_status <> 'approved' OR NEW.reviewed_by IS NULL OR NEW.reviewed_at IS NULL
                       OR NEW.review_checklist IS NULL OR NEW.source_case_id IS NULL) THEN
    RAISE EXCEPTION 'golden_requires_reviewed_approved' USING ERRCODE = 'EF003';
  END IF;

  IF TG_OP = 'UPDATE' AND ROW(NEW.*) IS DISTINCT FROM ROW(OLD.*) THEN
    NEW.revision := OLD.revision + 1;   -- whoever writes (API, worker, psql), stale editors are detected
    NEW.updated_at := now();
  ELSIF TG_OP = 'UPDATE' THEN
    NEW.revision := OLD.revision;
  END IF;
  RETURN NEW;
END $$;

CREATE TRIGGER eval_cases_guard BEFORE INSERT OR UPDATE OR DELETE ON eval_cases
  FOR EACH ROW EXECUTE FUNCTION eval_cases_guard();

-- ------------------------------------------------------------ eval_case_evidence guard
CREATE FUNCTION eval_case_evidence_guard() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE c record; ids uuid[];
BEGIN
  IF TG_OP = 'DELETE' AND NOT EXISTS (SELECT 1 FROM workspaces WHERE id = OLD.workspace_id) THEN RETURN OLD; END IF;
  IF TG_OP = 'INSERT' THEN ids := ARRAY[NEW.case_id];
  ELSIF TG_OP = 'DELETE' THEN ids := ARRAY[OLD.case_id];
  ELSE ids := ARRAY[OLD.case_id, NEW.case_id]; END IF;

  FOR c IN
    SELECT e.id, e.dataset_id, e.review_status, d.kind, d.frozen_at
    FROM eval_cases e JOIN eval_datasets d ON d.id = e.dataset_id WHERE e.id = ANY (ids)
  LOOP
    IF c.frozen_at IS NOT NULL THEN RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001'; END IF;
    IF c.review_status = 'approved' AND c.kind <> 'golden' THEN
      RAISE EXCEPTION 'material_edit_requires_review' USING ERRCODE = 'EF004';
    END IF;
  END LOOP;
  -- A missing parent is a cascade from the case's own deletion (or the FK will reject the row): nothing to guard.
  IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
  RETURN NEW;
END $$;

CREATE TRIGGER eval_case_evidence_guard BEFORE INSERT OR UPDATE OR DELETE ON eval_case_evidence
  FOR EACH ROW EXECUTE FUNCTION eval_case_evidence_guard();

-- ------------------------------------------------------------ eval_datasets guard
-- A frozen dataset never changes and is never deleted on its own. Deleting the workspace (tenant cleanup) still works:
-- by the time the cascade reaches the dataset the workspace row is already gone.
CREATE FUNCTION eval_datasets_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'UPDATE' THEN
    IF OLD.frozen_at IS NOT NULL THEN RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001'; END IF;
    IF NEW.kind = 'golden' AND OLD.kind <> 'golden' THEN
      RAISE EXCEPTION 'golden_only_via_promotion' USING ERRCODE = 'EF006';
    END IF;
    RETURN NEW;
  END IF;
  IF OLD.frozen_at IS NOT NULL AND EXISTS (SELECT 1 FROM workspaces WHERE id = OLD.workspace_id) THEN
    RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001';
  END IF;
  RETURN OLD;
END $$;

CREATE TRIGGER eval_datasets_guard BEFORE UPDATE OR DELETE ON eval_datasets
  FOR EACH ROW EXECUTE FUNCTION eval_datasets_guard();

-- ------------------------------------------------------------ golden datasets must be complete at COMMIT
-- Promotion creates the dataset, copies cases, then sets frozen_at, all in one transaction. A golden dataset that is not
-- frozen, or whose case count differs from its manifest, can never be committed.
CREATE FUNCTION eval_golden_complete_check() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE d record; n integer;
BEGIN
  SELECT kind, frozen_at, freeze_manifest INTO d FROM eval_datasets WHERE id = NEW.id;
  IF NOT FOUND OR d.kind <> 'golden' THEN RETURN NULL; END IF;
  SELECT count(*) INTO n FROM eval_cases WHERE dataset_id = NEW.id;
  IF d.frozen_at IS NULL OR n < 1 OR n <> (d.freeze_manifest ->> 'caseCount')::int THEN
    RAISE EXCEPTION 'golden_incomplete' USING ERRCODE = 'EF007';
  END IF;
  RETURN NULL;
END $$;

CREATE CONSTRAINT TRIGGER eval_golden_complete AFTER INSERT OR UPDATE ON eval_datasets
  DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION eval_golden_complete_check();
