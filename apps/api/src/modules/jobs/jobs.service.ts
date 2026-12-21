import { and, eq, inArray } from "drizzle-orm";
import { db, type Tx } from "../../db/client";
import { jobs } from "../../db/schema";
import { iso } from "../../lib/http";
import { NotFoundError } from "../../lib/errors";
import type { TenantContext } from "../workspaces/workspaces.service";

export interface EnqueuedJob {
  id: string;
  status: string;
  /** false when an identical job was already queued or running and was reused. */
  created: boolean;
}

export const ingestDedupeKey = (documentId: string, indexConfigId: string) => `ingest:${documentId}:${indexConfigId}`;

/**
 * Queues an `ingest_document` job INSIDE the caller's transaction, so a document row and its job commit together or not at all.
 * The partial unique index `jobs_dedupe_uq` guarantees at most one queued/running job per (document, index recipe),
 * which is what makes "100 identical uploads create exactly 1 ingestion" hold.
 * The Python worker (a later day) claims jobs with FOR UPDATE SKIP LOCKED.
 */
export async function enqueueIngestJob(
  tx: Tx,
  p: { workspaceId: string; documentId: string; indexConfigId: string; reason: "upload" | "reindex" },
): Promise<EnqueuedJob> {
  const dedupeKey = ingestDedupeKey(p.documentId, p.indexConfigId);
  for (let attempt = 0; attempt < 3; attempt++) {
    const [inserted] = await tx
      .insert(jobs)
      .values({
        workspaceId: p.workspaceId,
        type: "ingest_document",
        payload: { workspaceId: p.workspaceId, documentId: p.documentId, indexConfigId: p.indexConfigId, reason: p.reason },
        dedupeKey,
      })
      .onConflictDoNothing()
      .returning({ id: jobs.id, status: jobs.status });
    if (inserted) return { ...inserted, created: true };

    const [active] = await tx
      .select({ id: jobs.id, status: jobs.status })
      .from(jobs)
      .where(and(eq(jobs.dedupeKey, dedupeKey), inArray(jobs.status, ["queued", "running"])))
      .limit(1);
    if (active) return { ...active, created: false };
    // The active job finished between our INSERT and SELECT: try the insert again.
  }
  throw new Error("enqueueIngestJob: could not enqueue or find an active job");
}

export class JobService {
  /** `jobs` is not under row-level security, so the workspace check is explicit here. */
  async get(ctx: TenantContext, jobId: string) {
    const [row] = await db
      .select()
      .from(jobs)
      .where(and(eq(jobs.id, jobId), eq(jobs.workspaceId, ctx.workspaceId)))
      .limit(1);
    if (!row) throw new NotFoundError("Job not found.");
    return {
      id: row.id,
      type: row.type,
      status: row.status,
      attempts: row.attempts,
      maxAttempts: row.maxAttempts,
      lastError: row.lastError ? row.lastError.slice(0, 500) : null,
      createdAt: iso(row.createdAt),
      finishedAt: row.finishedAt ? iso(row.finishedAt) : null,
    };
  }
}
