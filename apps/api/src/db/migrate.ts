/**
 * Plain-SQL migration runner.
 *
 *  - Applies apps/api/src/db/migrations/*.sql in filename order, each in its own transaction.
 *  - Records every applied file with a SHA-256 checksum in `schema_migrations`.
 *  - Refuses to run if an already-applied file was edited (migrations are append-only).
 *  - Uses a Postgres advisory lock so two runners cannot migrate at the same time.
 *  - Must connect as the OWNER role (DATABASE_URL_OWNER), never the runtime app role.
 */
import { createHash } from "node:crypto";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Client } from "pg";

const here = path.dirname(fileURLToPath(import.meta.url));
const MIGRATIONS_DIR = path.join(here, "migrations");
const LOCK_KEY = 727_001; // arbitrary constant shared by all runners
// Runtime roles that must never touch schema_migrations. Override with DB_RUNTIME_ROLES="a,b".
const RUNTIME_ROLES = (process.env.DB_RUNTIME_ROLES ?? "evalrag_app,evalrag_worker")
  .split(",").map((r) => r.trim()).filter((r) => /^[a-z_][a-z0-9_]*$/.test(r));

const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");

export async function migrate(connectionString: string): Promise<string[]> {
  const client = new Client({ connectionString });
  await client.connect();
  const applied: string[] = [];
  try {
    await client.query("SELECT pg_advisory_lock($1)", [LOCK_KEY]);
    await client.query(`
      CREATE TABLE IF NOT EXISTS schema_migrations (
        id         text PRIMARY KEY,
        checksum   text NOT NULL,
        applied_at timestamptz NOT NULL DEFAULT now()
      )`);
    // Default privileges would let runtime roles write this bookkeeping table. Take that away.
    for (const role of RUNTIME_ROLES) {
      await client.query(
        `DO $$ BEGIN
           IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '${role}') THEN
             REVOKE ALL ON schema_migrations FROM ${role};
           END IF;
         END $$`,
      );
    }

    const files = (await readdir(MIGRATIONS_DIR)).filter((f) => f.endsWith(".sql")).sort();
    const done = new Map<string, string>(
      (await client.query<{ id: string; checksum: string }>("SELECT id, checksum FROM schema_migrations"))
        .rows.map((r) => [r.id, r.checksum]),
    );

    for (const file of files) {
      const sql = await readFile(path.join(MIGRATIONS_DIR, file), "utf8");
      const checksum = sha256(sql);
      const previous = done.get(file);
      if (previous) {
        if (previous !== checksum) {
          throw new Error(`Migration ${file} was edited after being applied. Add a new migration instead.`);
        }
        continue;
      }
      console.log(`applying ${file} ...`);
      try {
        await client.query("BEGIN");
        await client.query(sql);
        await client.query("INSERT INTO schema_migrations (id, checksum) VALUES ($1, $2)", [file, checksum]);
        await client.query("COMMIT");
      } catch (err) {
        await client.query("ROLLBACK");
        throw new Error(`Migration ${file} failed: ${(err as Error).message}`);
      }
      applied.push(file);
    }
  } finally {
    await client.query("SELECT pg_advisory_unlock($1)", [LOCK_KEY]).catch(() => undefined);
    await client.end();
  }
  return applied;
}

// CLI: `pnpm --filter api db:migrate`
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const url = process.env.DATABASE_URL_OWNER;
  if (!url) {
    console.error("DATABASE_URL_OWNER is not set");
    process.exit(1);
  }
  migrate(url)
    .then((applied) => console.log(applied.length ? `applied ${applied.length} migration(s)` : "database is up to date"))
    .catch((err) => {
      console.error(err.message);
      process.exit(1);
    });
}
