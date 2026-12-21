import { and, desc, eq, isNull, sql } from "drizzle-orm";
import type { Logger } from "pino";
import type { UploadConfig } from "../../config/uploads";
import { auditLog, documentIndexStatus, documents, jobs } from "../../db/schema";
import { setTenant, withTenant } from "../../db/withTenant";
import type { Tx } from "../../db/client";
import { NotFoundError, ValidationError } from "../../lib/errors";
import { iso, type RequestMeta } from "../../lib/http";
import type { ObjectStorage } from "../../lib/storage";
import { enqueueIngestJob } from "../jobs/jobs.service";
import type { TenantContext } from "../workspaces/workspaces.service";
import type { ReceivedUpload } from "./documents.upload";
import { decodeCursor, encodeCursor } from "./documents.schemas";
import { ensureDefaultIndexConfig } from "./indexConfigs";
import { documentKey } from "./keys";

interface Actor {
  userId: string;
  meta: RequestMeta;
}

type DocumentRow = typeof documents.$inferSelect;

const view = (d: DocumentRow) => ({
  id: d.id,
  filename: d.filename,
  mimeType: d.mimeType,
  sizeBytes: d.sizeBytes,
  contentSha256: Buffer.from(d.contentSha256).toString("hex"),
  status: d.status,
  error: d.error,
  pageCount: d.pageCount,
  createdAt: iso(d.createdAt),
  updatedAt: iso(d.updatedAt),
});

export class DocumentService {
  constructor(
    private readonly storage: ObjectStorage,
    private readonly config: UploadConfig,
    private readonly logger: Logger,
  ) {}

  // ------------------------------------------------------------------ upload

  /**
   * Turns a verified temp object into a document. Called after receiveUpload succeeded.
   *
   * Order matters, and it gives one invariant: a document row never points at a missing object.
   *   1. fast path: this workspace already has the bytes -> return that document
   *   2. copy temp -> content-addressed key (same bytes, same key, so repeating or racing is harmless)
   *   3. one transaction: insert document (ON CONFLICT DO NOTHING) + index status + job + audit row
   * A crash between 2 and 3 leaves an unreferenced object (storage cost only); a crash after 3 leaves a temp object
   * that the sweeper removes. Neither can break a document.
   */
  async finalize(ctx: TenantContext, actor: Actor, up: ReceivedUpload) {
    const existing = await this.findLive(ctx.workspaceId, up.sha256);
    if (existing) return { document: view(existing), deduplicated: true as const, job: null };

    const storageKey = documentKey(ctx.workspaceId, up.sha256.toString("hex"));
    await this.storage.copy(up.tempKey, storageKey);

    return withTenant(ctx.workspaceId, async (tx) => {
      const [inserted] = await tx
        .insert(documents)
        .values({
          workspaceId: ctx.workspaceId,
          uploadedBy: actor.userId,
          filename: up.filename,
          mimeType: up.mimeType,
          sizeBytes: up.sizeBytes,
          contentSha256: up.sha256,
          storageKey,
        })
        .onConflictDoNothing({
          target: [documents.workspaceId, documents.contentSha256],
          where: sql`${documents.deletedAt} IS NULL`,
        })
        .returning();

      if (!inserted) {
        // Another request stored the same bytes first. This one is a duplicate.
        const winner = await this.findLive(ctx.workspaceId, up.sha256, tx);
        if (!winner) throw new Error("finalize: conflict reported but no live document found");
        return { document: view(winner), deduplicated: true as const, job: null };
      }

      const config = await ensureDefaultIndexConfig(tx, ctx.workspaceId, this.config);
      await tx.insert(documentIndexStatus).values({ documentId: inserted.id, indexConfigId: config.id, workspaceId: ctx.workspaceId });
      const job = await enqueueIngestJob(tx, {
        workspaceId: ctx.workspaceId,
        documentId: inserted.id,
        indexConfigId: config.id,
        reason: "upload",
      });
      await this.audit(tx, ctx, actor, "document.upload", inserted.id, { filename: up.filename, sizeBytes: up.sizeBytes });
      return { document: view(inserted), deduplicated: false as const, job: { id: job.id, status: job.status } };
    });
  }

  // ------------------------------------------------------------------ read

  async list(ctx: TenantContext, q: { limit: number; cursor?: string | undefined; status?: string | undefined }) {
    const cursor = q.cursor ? decodeCursor(q.cursor) : null;
    if (q.cursor && !cursor) {
      throw new ValidationError([{ path: "cursor", message: "Invalid cursor.", code: "invalid_value" }]);
    }
    const rows = await withTenant(ctx.workspaceId, (tx) =>
      tx
        .select()
        .from(documents)
        .where(
          and(
            eq(documents.workspaceId, ctx.workspaceId),
            isNull(documents.deletedAt),
            q.status ? eq(documents.status, q.status) : undefined,
            cursor ? sql`(${documents.createdAt}, ${documents.id}) < (${cursor.createdAt}::timestamptz, ${cursor.id}::uuid)` : undefined,
          ),
        )
        .orderBy(desc(documents.createdAt), desc(documents.id))
        .limit(q.limit + 1),
    );
    const page = rows.slice(0, q.limit);
    const last = page[page.length - 1];
    return {
      documents: page.map(view),
      nextCursor: rows.length > q.limit && last ? encodeCursor(last.createdAt, last.id) : null,
    };
  }

  async get(ctx: TenantContext, id: string) {
    return withTenant(ctx.workspaceId, async (tx) => {
      const [doc] = await tx
        .select()
        .from(documents)
        .where(and(eq(documents.id, id), eq(documents.workspaceId, ctx.workspaceId), isNull(documents.deletedAt)))
        .limit(1);
      if (!doc) throw new NotFoundError("Document not found.");
      const indexes = await tx.select().from(documentIndexStatus).where(eq(documentIndexStatus.documentId, id));
      return {
        ...view(doc),
        indexes: indexes.map((i) => ({
          indexConfigId: i.indexConfigId,
          status: i.status,
          chunkCount: i.chunkCount,
          error: i.error,
          updatedAt: iso(i.updatedAt),
        })),
      };
    });
  }

  // ------------------------------------------------------------------ change

  /**
   * Soft delete. Queued ingestion jobs are canceled. The stored bytes are kept for a retention job to purge later;
   * that job must first check that no LIVE document shares the same content-addressed key (a re-upload creates one).
   */
  async remove(ctx: TenantContext, actor: Actor, id: string): Promise<void> {
    await withTenant(ctx.workspaceId, async (tx) => {
      const [doc] = await tx
        .update(documents)
        .set({ deletedAt: sql`now()` })
        .where(and(eq(documents.id, id), eq(documents.workspaceId, ctx.workspaceId), isNull(documents.deletedAt)))
        .returning({ id: documents.id });
      if (!doc) throw new NotFoundError("Document not found.");

      await tx
        .update(jobs)
        .set({ status: "canceled", finishedAt: sql`now()` })
        .where(and(eq(jobs.workspaceId, ctx.workspaceId), eq(jobs.status, "queued"), sql`${jobs.payload}->>'documentId' = ${id}`));
      await this.audit(tx, ctx, actor, "document.delete", id, {});
    });
  }

  /** Queues ingestion again for the default recipe. If a job is already queued or running it is reused. */
  async reindex(ctx: TenantContext, actor: Actor, id: string) {
    return withTenant(ctx.workspaceId, async (tx) => {
      const [doc] = await tx
        .select({ id: documents.id })
        .from(documents)
        .where(and(eq(documents.id, id), eq(documents.workspaceId, ctx.workspaceId), isNull(documents.deletedAt)))
        .limit(1);
      if (!doc) throw new NotFoundError("Document not found.");

      const config = await ensureDefaultIndexConfig(tx, ctx.workspaceId, this.config);
      await tx
        .insert(documentIndexStatus)
        .values({ documentId: id, indexConfigId: config.id, workspaceId: ctx.workspaceId })
        .onConflictDoUpdate({
          target: [documentIndexStatus.documentId, documentIndexStatus.indexConfigId],
          set: { status: "queued", error: null, updatedAt: sql`now()` },
        });
      const job = await enqueueIngestJob(tx, { workspaceId: ctx.workspaceId, documentId: id, indexConfigId: config.id, reason: "reindex" });
      if (job.created) await this.audit(tx, ctx, actor, "document.reindex", id, {});
      return { job: { id: job.id, status: job.status }, alreadyQueued: !job.created };
    });
  }

  // ------------------------------------------------------------------ internals

  private async findLive(workspaceId: string, sha: Buffer, tx?: Tx) {
    const run = (t: Tx) =>
      t
        .select()
        .from(documents)
        .where(and(eq(documents.workspaceId, workspaceId), eq(documents.contentSha256, sha), isNull(documents.deletedAt)))
        .limit(1);
    const [row] = tx ? await run(tx) : await withTenant(workspaceId, run);
    return row;
  }

  private async audit(tx: Tx, ctx: TenantContext, actor: Actor, action: string, entityId: string, metadata: Record<string, unknown>) {
    await setTenant(tx, ctx.workspaceId);
    await tx.insert(auditLog).values({
      workspaceId: ctx.workspaceId,
      actorUserId: actor.userId,
      action,
      entityType: "document",
      entityId,
      metadata,
      ip: actor.meta.ip,
    });
  }
}
