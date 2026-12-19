/**
 * Drift check: fails if the Drizzle TypeScript schema and the real database disagree
 * about which tables and columns exist. Run after every migration: `pnpm db:check`.
 * Connects with DATABASE_URL_OWNER (it only reads information_schema).
 */
import { is } from "drizzle-orm";
import { PgTable, getTableConfig } from "drizzle-orm/pg-core";
import { Client } from "pg";
import * as schema from "./schema";

const IGNORED_TABLES = new Set(["schema_migrations"]);

async function main() {
  const url = process.env.DATABASE_URL_OWNER;
  if (!url) throw new Error("DATABASE_URL_OWNER is not set");

  const inCode = new Map<string, Set<string>>();
  for (const value of Object.values(schema)) {
    if (is(value, PgTable)) {
      const cfg = getTableConfig(value);
      inCode.set(cfg.name, new Set(cfg.columns.map((c) => c.name)));
    }
  }

  const client = new Client({ connectionString: url });
  await client.connect();
  const { rows } = await client.query<{ table_name: string; column_name: string }>(`
    SELECT c.table_name, c.column_name
    FROM information_schema.columns c
    JOIN information_schema.tables t USING (table_schema, table_name)
    WHERE c.table_schema = 'public' AND t.table_type = 'BASE TABLE'`);
  await client.end();

  const inDb = new Map<string, Set<string>>();
  for (const r of rows) {
    if (IGNORED_TABLES.has(r.table_name)) continue;
    if (!inDb.has(r.table_name)) inDb.set(r.table_name, new Set());
    inDb.get(r.table_name)!.add(r.column_name);
  }

  const problems: string[] = [];
  for (const t of new Set([...inCode.keys(), ...inDb.keys()])) {
    const code = inCode.get(t);
    const db = inDb.get(t);
    if (!code) { problems.push(`table "${t}" exists in the database but not in the Drizzle schema`); continue; }
    if (!db) { problems.push(`table "${t}" is in the Drizzle schema but not in the database`); continue; }
    for (const c of db) if (!code.has(c)) problems.push(`column ${t}.${c} is in the database but not in the Drizzle schema`);
    for (const c of code) if (!db.has(c)) problems.push(`column ${t}.${c} is in the Drizzle schema but not in the database`);
  }

  if (problems.length) {
    console.error("SCHEMA DRIFT DETECTED:\n - " + problems.join("\n - "));
    process.exit(1);
  }
  const cols = [...inDb.values()].reduce((n, s) => n + s.size, 0);
  console.log(`schema check OK: ${inDb.size} tables, ${cols} columns match`);
}

main().catch((e) => { console.error(e.message); process.exit(1); });
