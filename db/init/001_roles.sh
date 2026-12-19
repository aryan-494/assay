#!/bin/sh
# Runs automatically by the postgres image on FIRST initialisation of the data volume only.
# Creates the three runtime roles and the extensions. Passwords come from the environment.
set -eu

: "${DB_OWNER_PASSWORD:?set DB_OWNER_PASSWORD}"
: "${DB_APP_PASSWORD:?set DB_APP_PASSWORD}"
: "${DB_WORKER_PASSWORD:?set DB_WORKER_PASSWORD}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -v owner_pw="$DB_OWNER_PASSWORD" \
  -v app_pw="$DB_APP_PASSWORD" \
  -v worker_pw="$DB_WORKER_PASSWORD" \
  -v dbname="$POSTGRES_DB" <<'SQL'

-- owner: runs migrations, owns every table. Not a superuser.
CREATE ROLE evalrag_owner  LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD :'owner_pw';
-- app: API + AI service at runtime. Subject to row-level security.
CREATE ROLE evalrag_app    LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD :'app_pw';
-- worker: background jobs. Subject to row-level security as well.
CREATE ROLE evalrag_worker LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD :'worker_pw';

GRANT CONNECT ON DATABASE :"dbname" TO evalrag_owner, evalrag_app, evalrag_worker;

-- Extensions need a superuser, so they are created here, not in migrations.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS citext;

-- The owner role owns the public schema so migrations can create objects.
ALTER SCHEMA public OWNER TO evalrag_owner;
GRANT USAGE ON SCHEMA public TO evalrag_app, evalrag_worker;

-- Tables and sequences the owner creates later are automatically usable by the runtime roles.
ALTER DEFAULT PRIVILEGES FOR ROLE evalrag_owner IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO evalrag_app, evalrag_worker;
ALTER DEFAULT PRIVILEGES FOR ROLE evalrag_owner IN SCHEMA public
  GRANT USAGE, SELECT ON SEQUENCES TO evalrag_app, evalrag_worker;
SQL
