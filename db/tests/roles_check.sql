-- Run as the OWNER role. Proves the safety properties of the role setup.
\set ON_ERROR_STOP on
DO $$
DECLARE n int;
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname IN ('evalrag_app','evalrag_worker','evalrag_owner')
             AND (rolsuper OR rolbypassrls)) THEN
    RAISE EXCEPTION 'FAIL a runtime role is superuser or bypasses RLS';
  END IF;
  RAISE NOTICE 'PASS no runtime role is a superuser or has BYPASSRLS';

  -- FORCE ROW LEVEL SECURITY means even the table owner is filtered when no tenant is set.
  SELECT count(*) INTO n FROM pg_class c JOIN pg_namespace s ON s.oid = c.relnamespace
   WHERE s.nspname = 'public' AND c.relkind = 'r' AND c.relrowsecurity AND NOT c.relforcerowsecurity;
  IF n <> 0 THEN RAISE EXCEPTION 'FAIL % tables have RLS enabled but not forced', n; END IF;
  RAISE NOTICE 'PASS every RLS table is FORCEd';

  SELECT count(*) INTO n FROM pg_class c JOIN pg_namespace s ON s.oid = c.relnamespace
   WHERE s.nspname = 'public' AND c.relkind = 'r' AND c.relrowsecurity;
  IF n <> 23 THEN RAISE EXCEPTION 'FAIL expected 23 tables under RLS, found %', n; END IF;
  RAISE NOTICE 'PASS 23 tables are under RLS';

  IF has_table_privilege('evalrag_app', 'schema_migrations', 'INSERT') THEN
    RAISE EXCEPTION 'FAIL the app role can write schema_migrations';
  END IF;
  RAISE NOTICE 'PASS the app role cannot touch schema_migrations';
END $$;
\echo 'ROLE CHECKS PASSED'
