import { sql } from "drizzle-orm";
import type { Logger } from "pino";
import { type Tx } from "../../db/client";
import { pgCodeOf, isUniqueViolation } from "../../db/errors";
import { withTenant } from "../../db/withTenant";
import { ConflictError, NotFoundError, ValidationError, AppError } from "../../lib/errors";
import { iso, type RequestMeta } from "../../lib/http";
import type { ObjectStorage } from "../../lib/storage";
import { decodeCursor, encodeCursor } from "../documents/documents.schemas";
import type { TenantContext } from "../workspaces/workspaces.service";
import { approvalSnapshot, questionKey } from "./eval.canonical";
import { inspectEvidence, TextLoader, type InspectedEvidence } from "./eval.evidence";
import {
  CASE_COLS, docsFor, evidenceFingerprint, evidenceFor, evidenceShapeProblem, getCase, getDataset, rowsOf,
  type CaseRow, type DatasetRow,
} from "./eval.repo";
import { answerableChecklist, unanswerableChecklist, type CaseType } from "./eval.schemas";

export interface Actor { userId: string; meta: RequestMeta }

export class StaleRevisionError extends AppError {
  constructor(currentRevision: number) {
    super(409, "stale_revision", "Conflict", "This case changed since you loaded it. Reload and review it again.", { currentRevision });
  }
}

/** Invariants enforced by the database (migration 0004) surface as the same 409s the API checks for first. */
export async function guardDb<T>(fn: () => Promise<T>): Promise<T> {
  try {
    return await fn();
  } catch (err) {
    if (err instanceof AppError) throw err;
    switch (pgCodeOf(err)) {
      case "EF001": throw new ConflictError("dataset_frozen", "This dataset is frozen and cannot be changed.");
      case "EF004": throw new ConflictError("material_edit_requires_review", "An approved case must be reopened before it is edited.");
      case "EF003": throw new ConflictError("golden_requires_reviewed_approved", "Only human-approved cases can enter a golden dataset.");
      case "EF005": throw new ConflictError("case_is_pinned", "A case cannot move between datasets.");
      case "EF006": throw new ConflictError("golden_only_via_promotion", "Golden datasets are created only by promotion.");
      case "EF007": throw new ConflictError("golden_incomplete", "The golden dataset was incomplete, so nothing was saved.");
    }
    if (isUniqueViolation(err, "eval_datasets_golden_snapshot_uq"))
      throw new ConflictError("snapshot_already_frozen", "This exact set of approved cases has already been frozen.");
    if (isUniqueViolation(err, "eval_datasets_golden_version_uq"))
      throw new ConflictError("version_conflict", "Another freeze took this version number. Try again.");
    throw err;
  }
}

const num = (v: unknown): number => Number(v ?? 0);
const primitiveSubset = (v: unknown): Record<string, string | number | boolean | null> => {
  const out: Record<string, string | number | boolean | null> = {};
  if (!v || typeof v !== "object" || Array.isArray(v)) return out;
  for (const [k, val] of Object.entries(v as Record<string, unknown>).slice(0, 24)) {
    if (!/^[A-Za-z][A-Za-z0-9_]{0,39}$/.test(k)) continue;
    if (typeof val === "string") out[k] = val.slice(0, 200);
    else if (typeof val === "number" && Number.isFinite(val)) out[k] = val;
    else if (typeof val === "boolean" || val === null) out[k] = val;
  }
  return out;
};
const modelOf = (v: unknown) => {
  const m = primitiveSubset(v);
  return { provider: typeof m.provider === "string" ? m.provider : null, model: typeof m.model === "string" ? m.model : null };
};

export class EvalService {
  constructor(readonly storage: ObjectStorage, readonly logger: Logger) {}

  // ------------------------------------------------------------ audit
  async audit(tx: Tx, ctx: TenantContext, actor: Actor, action: string, entityId: string, metadata: Record<string, unknown>) {
    await tx.execute(sql`INSERT INTO audit_log (workspace_id, actor_user_id, action, entity_type, entity_id, metadata, ip)
      VALUES (${ctx.workspaceId}, ${actor.userId}, ${action}, 'eval', ${entityId}, ${JSON.stringify(metadata)}::jsonb, ${actor.meta.ip})`);
  }

  // ------------------------------------------------------------ datasets
  async listDatasets(ctx: TenantContext, q: { limit: number; cursor?: string | undefined }) {
    const cur = q.cursor ? decodeCursor(q.cursor) : null;
    if (q.cursor && !cur) throw new ValidationError([{ path: "cursor", message: "Invalid cursor.", code: "custom" }]);
    return withTenant(ctx.workspaceId, async (tx) => {
      const rows = rowsOf<Record<string, unknown>>(await tx.execute(sql`
        SELECT d.id, d.name, d.description, d.kind, d.frozen_at AS "frozenAt", d.created_at AS "createdAt", d.created_at::text AS "createdAtText",
               d.lineage, d.version, d.source_dataset_id AS "sourceDatasetId",
               count(c.id)::int AS total,
               count(*) FILTER (WHERE c.review_status = 'pending')::int AS pending,
               count(*) FILTER (WHERE c.review_status = 'approved')::int AS approved,
               count(*) FILTER (WHERE c.review_status = 'rejected')::int AS rejected
        FROM eval_datasets d LEFT JOIN eval_cases c ON c.dataset_id = d.id
        WHERE d.workspace_id = ${ctx.workspaceId}
          ${cur ? sql`AND (d.created_at, d.id) < (${cur.createdAt}::timestamptz, ${cur.id}::uuid)` : sql``}
        GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC LIMIT ${q.limit + 1}`));
      const page = rows.slice(0, q.limit);
      const last = page[page.length - 1];
      return {
        items: page.map((r) => ({
          id: r["id"], name: r["name"], description: r["description"], kind: r["kind"],
          frozenAt: r["frozenAt"] ? iso(r["frozenAt"] as Date) : null, createdAt: iso(r["createdAt"] as Date),
          lineage: r["lineage"], version: r["version"], sourceDatasetId: r["sourceDatasetId"],
          counts: { total: num(r["total"]), pending: num(r["pending"]), approved: num(r["approved"]), rejected: num(r["rejected"]) },
        })),
        nextCursor: rows.length > q.limit && last ? encodeCursor(String(last["createdAtText"]), String(last["id"])) : null,
      };
    });
  }

  async getDatasetDetail(ctx: TenantContext, id: string) {
    return withTenant(ctx.workspaceId, async (tx) => {
      const d = await getDataset(tx, ctx.workspaceId, id);
      const matrix = rowsOf<{ caseType: string; reviewStatus: string; n: number }>(await tx.execute(sql`
        SELECT case_type AS "caseType", review_status AS "reviewStatus", count(*)::int AS n FROM eval_cases
        WHERE dataset_id = ${id} GROUP BY 1, 2`));
      const byStatus = { pending: 0, approved: 0, rejected: 0 };
      const byType: Record<CaseType, { total: number; approved: number }> = {
        single_hop: { total: 0, approved: 0 }, multi_hop: { total: 0, approved: 0 }, unanswerable: { total: 0, approved: 0 },
      };
      for (const m of matrix) {
        byStatus[m.reviewStatus as keyof typeof byStatus] += m.n;
        const t = byType[m.caseType as CaseType];
        t.total += m.n;
        if (m.reviewStatus === "approved") t.approved += m.n;
      }
      const approved = rowsOf<{ id: string; revision: number }>(await tx.execute(sql`
        SELECT id, revision FROM eval_cases WHERE dataset_id = ${id} AND review_status = 'approved'`));
      const job = rowsOf<Record<string, unknown>>(await tx.execute(sql`
        SELECT id, status, attempts, max_attempts AS "maxAttempts", last_error AS "lastError", created_at AS "createdAt",
               finished_at AS "finishedAt", payload ->> 'target' AS target
        FROM jobs WHERE workspace_id = ${ctx.workspaceId} AND type = 'generate_testset' AND payload ->> 'datasetId' = ${id}
        ORDER BY created_at DESC LIMIT 1`))[0];
      const attempts = rowsOf<{ outcome: string; reason: string | null; n: number }>(await tx.execute(sql`
        SELECT outcome, reason, count(*)::int AS n FROM testgen_attempts WHERE dataset_id = ${id}
        GROUP BY 1, 2 ORDER BY n DESC, 1, 2 LIMIT 40`));
      const descendants = d.kind === "golden" ? [] : rowsOf<{ id: string; name: string; version: number; frozenAt: Date }>(await tx.execute(sql`
        SELECT id, name, version, frozen_at AS "frozenAt" FROM eval_datasets
        WHERE workspace_id = ${ctx.workspaceId} AND source_dataset_id = ${id} AND kind = 'golden' ORDER BY version DESC LIMIT 20`));
      const mf = d.freezeManifest;
      return {
        id: d.id, name: d.name, description: d.description, kind: d.kind,
        createdAt: iso(d.createdAt), frozenAt: d.frozenAt ? iso(d.frozenAt) : null,
        lineage: d.lineage, version: d.version, sourceDatasetId: d.sourceDatasetId, snapshotSha256: d.snapshotSha256,
        stats: { total: byStatus.pending + byStatus.approved + byStatus.rejected, ...byStatus, byType },
        approvalSnapshot: approvalSnapshot(approved),
        generation: job ? {
          jobId: job["id"], status: job["status"], attempts: num(job["attempts"]), maxAttempts: num(job["maxAttempts"]),
          target: job["target"] === null || job["target"] === undefined ? null : num(job["target"]),
          lastError: job["lastError"] ? String(job["lastError"]).slice(0, 500) : null,
          createdAt: iso(job["createdAt"] as Date), finishedAt: job["finishedAt"] ? iso(job["finishedAt"] as Date) : null,
          ledger: attempts.map((a) => ({ outcome: a.outcome, reason: a.reason, count: a.n })),
        } : null,
        golden: d.kind === "golden" && mf ? {
          caseCount: num(mf["caseCount"]), corpusVersion: mf["corpusVersion"] === undefined ? null : num(mf["corpusVersion"]),
          sourceDatasetName: typeof mf["sourceDatasetName"] === "string" ? mf["sourceDatasetName"] : null,
          documents: Array.isArray(mf["documents"]) ? mf["documents"].length : 0,
        } : null,
        goldenDescendants: descendants.map((g) => ({ id: g.id, name: g.name, version: g.version, frozenAt: iso(g.frozenAt) })),
      };
    });
  }

  // ------------------------------------------------------------ cases
  async listCases(ctx: TenantContext, datasetId: string, q: { limit: number; cursor?: string | undefined; status?: string | undefined; type?: string | undefined }) {
    const cur = q.cursor ? decodeCursor(q.cursor) : null;
    if (q.cursor && !cur) throw new ValidationError([{ path: "cursor", message: "Invalid cursor.", code: "custom" }]);
    return withTenant(ctx.workspaceId, async (tx) => {
      await getDataset(tx, ctx.workspaceId, datasetId);
      const rows = rowsOf<CaseRow>(await tx.execute(sql`SELECT ${CASE_COLS} FROM eval_cases c
        WHERE c.dataset_id = ${datasetId} AND c.workspace_id = ${ctx.workspaceId}
          ${q.status ? sql`AND c.review_status = ${q.status}` : sql``}
          ${q.type ? sql`AND c.case_type = ${q.type}` : sql``}
          ${cur ? sql`AND (c.created_at, c.id) > (${cur.createdAt}::timestamptz, ${cur.id}::uuid)` : sql``}
        ORDER BY c.created_at, c.id LIMIT ${q.limit + 1}`));
      const page = rows.slice(0, q.limit);
      const last = page[page.length - 1];
      return {
        items: page.map((c) => this.caseSummary(c)),
        nextCursor: rows.length > q.limit && last ? encodeCursor(last.createdAtText, last.id) : null,
      };
    });
  }

  caseSummary(c: CaseRow) {
    return {
      id: c.id, datasetId: c.datasetId, caseType: c.caseType, question: c.question, referenceAnswer: c.referenceAnswer,
      reviewStatus: c.reviewStatus, revision: c.revision, reviewedBy: c.reviewedBy,
      reviewedAt: c.reviewedAt ? iso(c.reviewedAt) : null, evidenceCount: c.evidenceCount, createdAt: iso(c.createdAt),
    };
  }

  async getCaseDetail(ctx: TenantContext, datasetId: string, caseId: string) {
    const snap = await withTenant(ctx.workspaceId, async (tx) => {
      const d = await getDataset(tx, ctx.workspaceId, datasetId);
      const c = await getCase(tx, ctx.workspaceId, datasetId, caseId);
      const ev = (await evidenceFor(tx, [caseId])).get(caseId) ?? [];
      const docs = await docsFor(tx, ctx.workspaceId, ev.map((e) => e.documentId));
      return { d, c, ev, docs };
    });
    // Storage reads happen outside the transaction.
    const evidence = await inspectEvidence(snap.ev, snap.docs, new TextLoader(this.storage), { context: true });
    return this.caseDetail(snap.d, snap.c, evidence);
  }

  caseDetail(d: DatasetRow, c: CaseRow, evidence: InspectedEvidence[]) {
    const g = c.generation ?? {};
    return {
      ...this.caseSummary(c),
      datasetFrozen: d.frozenAt !== null, datasetKind: d.kind,
      reviewNote: c.reviewNote, reviewChecklist: c.reviewChecklist ? primitiveSubset(c.reviewChecklist) : null,
      sourceCaseId: c.sourceCaseId,
      evidenceShapeProblem: evidenceShapeProblem(c.caseType, c.evidenceCount),
      evidence: evidence.map((e) => ({
        id: e.id, documentId: e.documentId, filename: e.filename, parseVersion: e.parseVersion,
        charStart: e.charStart, charEnd: e.charEnd, text: e.evidenceText, status: e.status, before: e.before, after: e.after,
      })),
      provenance: {
        promptVersion: typeof g["promptVersion"] === "string" ? g["promptVersion"] : null,
        generatedAt: typeof g["generatedAt"] === "string" ? g["generatedAt"] : null,
        generator: modelOf(g["generator"]), criticModel: modelOf(g["criticModel"]),
        critic: primitiveSubset(g["critic"]), support: primitiveSubset(g["support"]), retrieval: primitiveSubset(g["retrieval"]),
        dedup: primitiveSubset(g["dedup"]),
        corpusVersionStart: typeof g["corpusVersionStart"] === "number" ? g["corpusVersionStart"] : null,
        corpusVersionAtPersist: typeof g["corpusVersionAtPersist"] === "number" ? g["corpusVersionAtPersist"] : null,
      },
    };
  }

  // ------------------------------------------------------------ shared mutation preamble
  /** Locks the dataset row FOR SHARE (so a freeze, which takes FOR UPDATE, cannot interleave) and the case FOR UPDATE. */
  async lockCase(tx: Tx, ctx: TenantContext, datasetId: string, caseId: string, expectedRevision: number) {
    const d = await getDataset(tx, ctx.workspaceId, datasetId, "share");
    if (d.frozenAt) throw new ConflictError("dataset_frozen", "This dataset is frozen and cannot be changed.");
    const c = await getCase(tx, ctx.workspaceId, datasetId, caseId, "update");
    if (c.revision !== expectedRevision) throw new StaleRevisionError(c.revision);
    return { d, c };
  }

  async afterMutation(tx: Tx, ctx: TenantContext, datasetId: string, caseId: string) {
    const d = await getDataset(tx, ctx.workspaceId, datasetId);
    const c = await getCase(tx, ctx.workspaceId, datasetId, caseId);
    const ev = (await evidenceFor(tx, [caseId])).get(caseId) ?? [];
    const docs = await docsFor(tx, ctx.workspaceId, ev.map((e) => e.documentId));
    return { d, c, ev, docs };
  }

  // ------------------------------------------------------------ edit
  async editCase(ctx: TenantContext, actor: Actor, datasetId: string, caseId: string, body: {
    revision: number; question?: string; referenceAnswer?: string | null; caseType?: "single_hop" | "multi_hop"; reviewNote?: string | null;
  }) {
    const done = await guardDb(() => withTenant(ctx.workspaceId, async (tx) => {
      const { c } = await this.lockCase(tx, ctx, datasetId, caseId, body.revision);
      const bad = (path: string, message: string) => new ValidationError([{ path, message, code: "custom" }]);
      const question = body.question ?? c.question;
      let answer = body.referenceAnswer === undefined ? c.referenceAnswer : body.referenceAnswer;
      let caseType = c.caseType;
      if (body.caseType !== undefined) {
        if (c.caseType === "unanswerable") throw bad("caseType", "An unanswerable case cannot be re-typed.");
        caseType = body.caseType;
      }
      if (caseType === "unanswerable" && answer !== null) throw bad("referenceAnswer", "An unanswerable case has no reference answer.");
      if (caseType !== "unanswerable" && (answer === null || answer === "")) throw bad("referenceAnswer", "A reference answer is required.");
      const shape = evidenceShapeProblem(caseType, c.evidenceCount);
      if (shape && caseType !== c.caseType) throw bad("caseType", `This case has ${c.evidenceCount} evidence span(s): ${shape}.`);
      if (answer === undefined) answer = null;
      const material = question !== c.question || answer !== c.referenceAnswer || caseType !== c.caseType;
      const noteChanged = body.reviewNote !== undefined && body.reviewNote !== c.reviewNote;
      if (!material && !noteChanged) return { unchanged: true as const, ...(await this.afterMutation(tx, ctx, datasetId, caseId)) };
      if (material) {
        const key = questionKey(question);
        const others = rowsOf<{ question: string }>(await tx.execute(sql`SELECT question FROM eval_cases
          WHERE dataset_id = ${datasetId} AND id <> ${caseId} LIMIT 10000`));
        if (others.some((o) => questionKey(o.question) === key)) throw new ConflictError("duplicate_question", "Another case in this dataset asks the same question.");
      }
      const note = body.reviewNote === undefined ? c.reviewNote : body.reviewNote;
      if (material) {
        // Any material change sends the case back to review: a previous approval does not cover new content.
        await tx.execute(sql`UPDATE eval_cases SET question = ${question}, reference_answer = ${answer}, case_type = ${caseType},
          review_status = 'pending', reviewed_by = NULL, reviewed_at = NULL, review_checklist = NULL, review_note = ${note}
          WHERE id = ${caseId}`);
      } else {
        await tx.execute(sql`UPDATE eval_cases SET review_note = ${note} WHERE id = ${caseId}`);
      }
      await this.audit(tx, ctx, actor, "eval.case.edit", caseId, {
        datasetId, fromRevision: c.revision, material, demoted: material && c.reviewStatus !== "pending",
      });
      return { unchanged: false as const, ...(await this.afterMutation(tx, ctx, datasetId, caseId)) };
    }));
    const evidence = await inspectEvidence(done.ev, done.docs, new TextLoader(this.storage), { context: true });
    return this.caseDetail(done.d, done.c, evidence);
  }

  // ------------------------------------------------------------ approve / reject / reopen
  async approveCase(ctx: TenantContext, actor: Actor, datasetId: string, caseId: string, body: {
    revision: number; checklist: Record<string, boolean>; reviewNote?: string | null | undefined;
  }) {
    // Phase 1: read what will be judged.
    const first = await withTenant(ctx.workspaceId, async (tx) => {
      const { d, c, ev, docs } = await this.afterMutation(tx, ctx, datasetId, caseId);
      return { d, c, ev, docs };
    });
    if (first.d.frozenAt) throw new ConflictError("dataset_frozen", "This dataset is frozen and cannot be changed.");
    if (first.c.revision !== body.revision) throw new StaleRevisionError(first.c.revision);
    if (first.c.reviewStatus !== "pending") throw new ConflictError("invalid_transition", `A ${first.c.reviewStatus} case cannot be approved. Reopen it first.`);
    const schema = first.c.caseType === "unanswerable" ? unanswerableChecklist : answerableChecklist;
    const parsed = schema.safeParse(body.checklist);
    if (!parsed.success) {
      throw new ValidationError(parsed.error.issues.map((i) => ({
        path: "checklist." + i.path.map(String).join("."), message: "Every review item must be explicitly confirmed.", code: i.code,
      })));
    }
    const shape = evidenceShapeProblem(first.c.caseType, first.ev.length);
    if (shape) throw new ConflictError("evidence_shape_invalid", `The evidence does not fit the case type (${shape}).`);
    const fingerprint = evidenceFingerprint(first.ev, first.docs);
    if (first.c.caseType !== "unanswerable") {
      // Phase 2: outside any transaction, confirm every span against the current source text.
      const checked = await inspectEvidence(first.ev, first.docs, new TextLoader(this.storage), { context: false });
      const bad = checked.filter((e) => e.status !== "valid");
      if (bad.length) {
        throw new AppError(409, "evidence_invalid", "Conflict", "Some evidence no longer matches its source document.", {
          problems: bad.map((e) => ({ evidenceId: e.id, status: e.status })),
        });
      }
    }
    // Phase 3: write, but only if nothing the check depended on has moved.
    const done = await guardDb(() => withTenant(ctx.workspaceId, async (tx) => {
      const { c } = await this.lockCase(tx, ctx, datasetId, caseId, body.revision);
      if (c.reviewStatus !== "pending") throw new ConflictError("invalid_transition", `A ${c.reviewStatus} case cannot be approved. Reopen it first.`);
      const ev = (await evidenceFor(tx, [caseId])).get(caseId) ?? [];
      const docs = await docsFor(tx, ctx.workspaceId, ev.map((e) => e.documentId));
      if (evidenceFingerprint(ev, docs) !== fingerprint) throw new ConflictError("evidence_changed", "The source documents changed while you were reviewing. Review the evidence again.");
      await tx.execute(sql`UPDATE eval_cases SET review_status = 'approved', reviewed_by = ${actor.userId}, reviewed_at = now(),
        review_checklist = ${JSON.stringify(parsed.data)}::jsonb,
        review_note = ${body.reviewNote === undefined ? c.reviewNote : body.reviewNote} WHERE id = ${caseId}`);
      await this.audit(tx, ctx, actor, "eval.case.approve", caseId, { datasetId, fromRevision: c.revision });
      return this.afterMutation(tx, ctx, datasetId, caseId);
    }));
    const evidence = await inspectEvidence(done.ev, done.docs, new TextLoader(this.storage), { context: true });
    return this.caseDetail(done.d, done.c, evidence);
  }

  async rejectCase(ctx: TenantContext, actor: Actor, datasetId: string, caseId: string, body: { revision: number; reason?: string | null | undefined }) {
    return this.transition(ctx, actor, datasetId, caseId, body.revision, "eval.case.reject", (c) => {
      if (c.reviewStatus !== "pending") throw new ConflictError("invalid_transition", `A ${c.reviewStatus} case cannot be rejected. Reopen it first.`);
      return sql`UPDATE eval_cases SET review_status = 'rejected', reviewed_by = ${actor.userId}, reviewed_at = now(), review_checklist = NULL,
        review_note = ${body.reason === undefined ? c.reviewNote : body.reason} WHERE id = ${caseId}`;
    });
  }

  async reopenCase(ctx: TenantContext, actor: Actor, datasetId: string, caseId: string, body: { revision: number }) {
    return this.transition(ctx, actor, datasetId, caseId, body.revision, "eval.case.reopen", (c) => {
      if (c.reviewStatus === "pending") throw new ConflictError("invalid_transition", "This case is already pending review.");
      return sql`UPDATE eval_cases SET review_status = 'pending', reviewed_by = NULL, reviewed_at = NULL, review_checklist = NULL WHERE id = ${caseId}`;
    });
  }

  private async transition(ctx: TenantContext, actor: Actor, datasetId: string, caseId: string, revision: number, action: string,
    build: (c: CaseRow) => ReturnType<typeof sql>) {
    const done = await guardDb(() => withTenant(ctx.workspaceId, async (tx) => {
      const { c } = await this.lockCase(tx, ctx, datasetId, caseId, revision);
      await tx.execute(build(c));
      await this.audit(tx, ctx, actor, action, caseId, { datasetId, fromRevision: c.revision, from: c.reviewStatus });
      return this.afterMutation(tx, ctx, datasetId, caseId);
    }));
    const evidence = await inspectEvidence(done.ev, done.docs, new TextLoader(this.storage), { context: true });
    return this.caseDetail(done.d, done.c, evidence);
  }
}

export { NotFoundError };
