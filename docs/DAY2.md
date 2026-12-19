# Day 2: Database, roles, migrations, typed schema

Goal: a Postgres with 29 tables, tenant isolation (RLS) that is proven by tests, a migration runner, and a typed Drizzle schema that cannot silently drift.

Tested on Postgres 16.15 + pgvector 0.6.0. NOT tested here: the `pgvector/pgvector:pg16` Docker image itself, docker-compose wiring, and Windows. If a step fails on your machine, paste the exact error.

## 0. Copy the pack into your repo
Keep the paths. If your Day 1 layout differs, adapt the paths.

| From the pack | To |
|---|---|
| `db/` | `db/` |
| `apps/api/src/db/` | `apps/api/src/db/` |
| `apps/api/tests/`, `vitest.config.ts`, `drizzle.config.ts`, `tsconfig.json` | `apps/api/` (do not overwrite your own tsconfig if it already works; compare) |
| `docker-compose.dev.yml` | repo root |
| `.gitattributes` | repo root (keeps `.sh` files on LF line endings; without it Windows breaks the init script) |
| `env.example.additions` | merge into `.env.example` and `.env` |
| `*.snippet.json` | merge the scripts and dependencies into the matching `package.json` |

## 1. Install dependencies (PowerShell, repo root)
```powershell
pnpm --filter api add drizzle-orm pg
pnpm --filter api add -D drizzle-kit tsx typescript vitest @types/pg @types/node
```
Add the `db:*` scripts to the root `package.json` and `db:migrate`, `db:check`, `db:pull`, `test`, `typecheck` to `apps/api/package.json` (see the snippet files).

## 2. Start Postgres with a FRESH volume
The role script runs only when the data volume is created. If you already ran Postgres on Day 1, reset once:
```powershell
pnpm db:reset
pnpm db:up
```
(No `pnpm`-based workflow yet? Use: `docker compose -f docker-compose.yml -f docker-compose.dev.yml down -v` then `... up -d postgres redis minio`.)

Do not want to lose data? Run the script on the existing volume instead:
```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec -T postgres sh /docker-entrypoint-initdb.d/001_roles.sh
```
That requires the `DB_*_PASSWORD` variables to be set in the container (the dev override does this) and the script mounted at that path in your base compose file.

Check the container is healthy: `docker compose ps`.

## 3. Migrate
```powershell
pnpm db:migrate
```
Expected: `applied 0000_init_schema.sql`. Run it again: `database is up to date`.

## 4. Prove it works
```powershell
pnpm db:test     # SQL checks inside the container: roles, RLS on 23 tables, 12 smoke checks
pnpm db:check    # Drizzle schema vs real database (29 tables, 293 columns)
pnpm --filter api typecheck
pnpm --filter api test   # 5 integration tests against the app role
```
Every one must pass before you commit.

## 5. Commit
```powershell
git add db apps/api docker-compose.dev.yml .gitattributes .env.example package.json pnpm-lock.yaml
git status        # confirm .env is NOT listed
git commit -m "feat(db): schema, roles, migration runner, drizzle types, RLS tests"
```

## What each piece does
- `001_roles.sh`: three login roles, none superuser, none BYPASSRLS. A superuser or BYPASSRLS role ignores RLS, so the app must never connect as one.
- `0000_init_schema.sql`: the blueprint DDL, unchanged.
- `migrate.ts`: applies numbered SQL files in order, one transaction each, stores checksums, refuses edited history, takes an advisory lock, and revokes `schema_migrations` from the runtime roles.
- `withTenant.ts`: the only way to touch tenant tables. It opens a transaction and sets `app.workspace_id` for that transaction only. Outside it, queries see zero rows (fails closed).
- `check-schema.ts`: fails when Drizzle and Postgres disagree.
- Tests: tenant B cannot read or write tenant A, no context means no rows, and 100 simultaneous identical uploads create exactly one document.

## Known limits
- The `jobs` and `workspace_members` tables are deliberately outside RLS (workers claim across tenants; membership is looked up before the tenant is known). Access to them is controlled by code and grants, so keep every query on them narrow.
- HNSW `iterative_scan` needs pgvector 0.8+. Check the version your image ships: `SELECT extversion FROM pg_extension WHERE extname='vector';`
- `drizzle-kit pull` output needs the small patches already applied in `tables.ts`. If you regenerate, re-apply them, then run `pnpm db:check`.
- Seed prices: fill `db/seed/model_prices.sql.template` from the provider pricing pages. Do not guess numbers.

## Definition of done for Day 2
- [ ] `pnpm db:migrate` is a no-op the second time
- [ ] `db:test`, `db:check`, `typecheck`, `test` all green
- [ ] `.env` not committed; `.sh` files committed with LF endings
- [ ] One commit pushed
