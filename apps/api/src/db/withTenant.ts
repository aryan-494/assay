import { sql } from "drizzle-orm";
import { db, type Tx } from "./client";

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * Runs `fn` inside a transaction whose Postgres setting `app.workspace_id` is the given workspace.
 * Row-level security policies read that setting, so every query inside `fn` can only see
 * and write rows of this workspace. The `true` argument makes the setting transaction-local,
 * which is safe with connection pooling.
 *
 * Call this for ALL access to tenant tables. Never pass a workspace id from user input
 * without first verifying membership (see the tenantContext middleware).
 */
export async function withTenant<T>(workspaceId: string, fn: (tx: Tx) => Promise<T>): Promise<T> {
  if (!UUID_RE.test(workspaceId)) {
    throw new Error("withTenant: workspaceId must be a UUID");
  }
  return db.transaction(async (tx) => {
    await tx.execute(sql`SELECT set_config('app.workspace_id', ${workspaceId}, true)`);
    return fn(tx);
  });
}
