import { sql } from "drizzle-orm";
import { db, type Tx } from "./client";

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export const isUuid = (value: string): boolean => UUID_RE.test(value);

/**
 * Points the CURRENT transaction at one workspace. Row-level security policies read this setting.
 * `true` = transaction-local, so it is discarded at COMMIT/ROLLBACK and cannot leak between
 * requests that share a pooled connection.
 */
export async function setTenant(tx: Tx, workspaceId: string): Promise<void> {
  if (!isUuid(workspaceId)) throw new Error("setTenant: workspaceId must be a UUID");
  await tx.execute(sql`SELECT set_config('app.workspace_id', ${workspaceId}, true)`);
}

/**
 * Runs `fn` inside a transaction scoped to one workspace.
 * Use it for ALL access to tenant tables. Never pass a workspace id that came from user input
 * without first verifying membership (see the tenantContext middleware).
 */
export async function withTenant<T>(workspaceId: string, fn: (tx: Tx) => Promise<T>): Promise<T> {
  if (!isUuid(workspaceId)) throw new Error("withTenant: workspaceId must be a UUID");
  return db.transaction(async (tx) => {
    await setTenant(tx, workspaceId);
    return fn(tx);
  });
}
