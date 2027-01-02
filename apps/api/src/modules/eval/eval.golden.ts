import { randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { withTenant } from "../../db/withTenant";
import { AppError, ConflictError } from "../../lib/errors";
import { iso } from "../../lib/http";
import type { TenantContext } from "../workspaces/workspaces.service";
import { approvalSnapshot, canonicalJson, canonicalPretty, questionKey, sha256Hex } from "./eval.canonical";
import { inspectEvidence, TextLoader, type DocRow, type EvidenceRow } from "./eval.evidence";
import { docsFor, evidenceFingerprint, evidenceFor, evidenceShapeProblem, getDataset, rowsOf, CASE_COLS, type CaseRow } from "./eval.repo";
import { guardDb, type Actor, type EvalService } from "./eval.service";

export const GOLDEN_FORMAT = "assay.golden";
export const GOLDEN_FORMAT_VERSION = 1;

interface Approved { c: CaseRow; ev: EvidenceRow[] }

const problemsList = (p: { caseId: string; problem: string }[]) => p.slice(0, 50);

export class GoldenService {
  constructor(private readonly base: EvalService) {}

  /** Reads the approved set of an open dataset. Used twice: to validate outside a transaction, and again under lock. */
  private async readApproved(tx: Parameters<Parameters<typeof withTenant>[1]>[0], ctx: TenantContext, datasetId: string, lock: boolean) {
    const d = await getDataset(tx, ctx.workspaceId, datasetId, lock ? "update" : undefined);
    if (d.frozenAt) throw new ConflictError("dataset_frozen", "This dataset is already frozen.");
    if (d.kind !== "synthetic") throw new ConflictError("not_promotable", "Only a synthetic candidate dataset can be promoted.");
    const cases = rowsOf<CaseRow>(await tx.execute(sql`SELECT ${CASE_COLS} FROM eval_cases c
      WHERE c.dataset_id = ${datasetId} AND c.review_status = 'approved' ORDER BY c.id${lock ? sql` FOR UPDATE` : sql``}`));
    const evs = await evidenceFor(tx, cases.map((c) => c.id));
    const approved: Approved[] = cases.map((c) => ({ c, ev: evs.get(c.id) ?? [] }));
    const docs = await docsFor(tx, ctx.workspaceId, approved.flatMap((a) => a.ev.map((e) => e.documentId)));
    return { d, approved, docs };
  }

  async promote(ctx: TenantContext, actor: Actor, datasetId: string, input: {
    lineage: string; approvalSnapshot: string; expectedApproved: number; confirm: true;
  }) {
    const snapshotConflict = () => new ConflictError("snapshot_changed", "The approved cases changed since you loaded this page. Reload and confirm again.");
    // 1. Read (no lock) and check everything that can be checked without the source text.
    const first = await withTenant(ctx.workspaceId, (tx) => this.readApproved(tx, ctx, datasetId, false));
    if (first.approved.length === 0) throw new ConflictError("no_approved_cases", "There are no approved cases to freeze.");
    if (first.approved.length !== input.expectedApproved || approvalSnapshot(first.approved.map((a) => a.c)) !== input.approvalSnapshot) throw snapshotConflict();
    const problems: { caseId: string; problem: string }[] = [];
    const seen = new Map<string, string>();
    for (const a of first.approved) {
      const shape = evidenceShapeProblem(a.c.caseType, a.ev.length);
      if (shape) problems.push({ caseId: a.c.id, problem: shape });
      const key = questionKey(a.c.question);
      const other = seen.get(key);
      if (other) problems.push({ caseId: a.c.id, problem: "duplicate_question" });
      else seen.set(key, a.c.id);
      if (a.c.caseType !== "unanswerable" && !a.c.referenceAnswer) problems.push({ caseId: a.c.id, problem: "missing_reference_answer" });
    }
    if (problems.length) throw new AppError(409, "cases_not_eligible", "Conflict", "Some approved cases cannot be frozen.", { problems: problemsList(problems) });

    // 2. Outside any transaction: every span must still match the source text.
    const loader = new TextLoader(this.base.storage);
    for (const a of first.approved) {
      if (a.c.caseType === "unanswerable") continue;
      for (const e of await inspectEvidence(a.ev, first.docs, loader, { context: false })) {
        if (e.status !== "valid") problems.push({ caseId: a.c.id, problem: `evidence_${e.status}` });
      }
    }
    if (problems.length) throw new AppError(409, "evidence_invalid", "Conflict", "Some evidence no longer matches its source document.", { problems: problemsList(problems) });
    const fingerprints = new Map(first.approved.map((a) => [a.c.id, evidenceFingerprint(a.ev, first.docs)]));

    // 3. One transaction: lock, re-verify, copy, freeze.
    const out = await guardDb(() => withTenant(ctx.workspaceId, async (tx) => {
      const locked = await this.readApproved(tx, ctx, datasetId, true);
      if (locked.approved.length !== input.expectedApproved || approvalSnapshot(locked.approved.map((a) => a.c)) !== input.approvalSnapshot) throw snapshotConflict();
      for (const a of locked.approved) {
        if (evidenceFingerprint(a.ev, locked.docs) !== fingerprints.get(a.c.id)) {
          throw new ConflictError("evidence_changed", "A source document changed during the freeze. Nothing was frozen; try again.");
        }
      }
      await tx.execute(sql`SELECT pg_advisory_xact_lock(hashtextextended(${"golden:" + ctx.workspaceId + ":" + input.lineage}, 0))`);
      const [{ v }] = rowsOf<{ v: number }>(await tx.execute(sql`SELECT coalesce(max(version), 0)::int + 1 AS v FROM eval_datasets
        WHERE workspace_id = ${ctx.workspaceId} AND kind = 'golden' AND lineage = ${input.lineage}`)) as [{ v: number }];
      const corpus = rowsOf<{ cv: string }>(await tx.execute(sql`SELECT corpus_version::text AS cv FROM workspaces WHERE id = ${ctx.workspaceId}`))[0]?.cv ?? "0";
      const typeCounts = { single_hop: 0, multi_hop: 0, unanswerable: 0 } as Record<string, number>;
      for (const a of locked.approved) typeCounts[a.c.caseType] = (typeCounts[a.c.caseType] ?? 0) + 1;
      const usedDocs = [...new Map(locked.approved.flatMap((a) => a.ev).map((e) => [e.documentId, locked.docs.get(e.documentId)!] as const)).values()]
        .sort((x, y) => x.id.localeCompare(y.id));
      const goldenId = randomUUID();
      const name = `${input.lineage}-v${v}`;
      const manifest = {
        formatVersion: GOLDEN_FORMAT_VERSION, caseCount: locked.approved.length, typeCounts,
        sourceDatasetId: datasetId, sourceDatasetName: locked.d.name, corpusVersion: Number(corpus), snapshotSha256: input.approvalSnapshot,
        documents: usedDocs.map((d: DocRow) => ({ id: d.id, filename: d.filename, contentSha256: d.sha256, parseVersion: d.parseVersion })),
      };
      await tx.execute(sql`INSERT INTO eval_datasets (id, workspace_id, name, description, kind, created_by, lineage, version, source_dataset_id,
          frozen_by, freeze_manifest, snapshot_sha256)
        VALUES (${goldenId}, ${ctx.workspaceId}, ${name}, ${"Golden dataset frozen from " + locked.d.name}, 'golden', ${actor.userId}, ${input.lineage}, ${v},
          ${datasetId}, ${actor.userId}, ${JSON.stringify(manifest)}::jsonb, ${input.approvalSnapshot})`);
      for (const a of locked.approved) {
        const id = randomUUID();
        await tx.execute(sql`INSERT INTO eval_cases (id, workspace_id, dataset_id, case_type, question, reference_answer, review_status, reviewed_by,
            reviewed_at, review_checklist, review_note, source_case_id, generation)
          SELECT ${id}, workspace_id, ${goldenId}, case_type, question, reference_answer, review_status, reviewed_by, reviewed_at, review_checklist,
            review_note, id, generation FROM eval_cases WHERE id = ${a.c.id}`);
        await tx.execute(sql`INSERT INTO eval_case_evidence (workspace_id, case_id, document_id, parse_version, char_start, char_end, evidence_text)
          SELECT workspace_id, ${id}, document_id, parse_version, char_start, char_end, evidence_text FROM eval_case_evidence WHERE case_id = ${a.c.id} ORDER BY id`);
      }
      await tx.execute(sql`UPDATE eval_datasets SET frozen_at = now() WHERE id = ${goldenId}`);
      await this.base.audit(tx, ctx, actor, "eval.dataset.freeze", goldenId, { sourceDatasetId: datasetId, version: v, cases: locked.approved.length, snapshotSha256: input.approvalSnapshot });
      return { id: goldenId, name, version: v, caseCount: locked.approved.length };
    }));
    return { ...out, lineage: input.lineage, sourceDatasetId: datasetId, snapshotSha256: input.approvalSnapshot };
  }

  /** Deterministic export of a frozen golden dataset. Same dataset, same bytes, every time. */
  async exportGolden(ctx: TenantContext, datasetId: string) {
    return withTenant(ctx.workspaceId, async (tx) => {
      const d = await getDataset(tx, ctx.workspaceId, datasetId);
      if (d.kind !== "golden" || !d.frozenAt || !d.freezeManifest) throw new ConflictError("dataset_not_golden", "Only a frozen golden dataset can be exported.");
      const cases = rowsOf<CaseRow>(await tx.execute(sql`SELECT ${CASE_COLS} FROM eval_cases c WHERE c.dataset_id = ${datasetId} ORDER BY c.id`));
      const evs = await evidenceFor(tx, cases.map((c) => c.id));
      const m = d.freezeManifest as Record<string, unknown>;
      const body = {
        format: GOLDEN_FORMAT, formatVersion: GOLDEN_FORMAT_VERSION,
        dataset: {
          id: d.id, workspaceId: d.workspaceId, name: d.name, lineage: d.lineage, version: d.version,
          frozenAt: iso(d.frozenAt), frozenBy: d.frozenBy, sourceDatasetId: d.sourceDatasetId, snapshotSha256: d.snapshotSha256,
          corpusVersion: m["corpusVersion"], caseCount: cases.length, typeCounts: m["typeCounts"],
        },
        documents: m["documents"],
        cases: cases.map((c) => {
          const g = (c.generation ?? {}) as Record<string, unknown>;
          const pick = (v: unknown) => (v && typeof v === "object" && !Array.isArray(v) ? { provider: (v as any).provider ?? null, model: (v as any).model ?? null } : null);
          return {
            id: c.id, sourceCaseId: c.sourceCaseId, type: c.caseType, question: c.question, referenceAnswer: c.referenceAnswer,
            evidence: (evs.get(c.id) ?? []).map((e) => ({
              documentId: e.documentId, parseVersion: e.parseVersion, charStart: e.charStart, charEnd: e.charEnd, text: e.evidenceText,
            })),
            review: { reviewedBy: c.reviewedBy, reviewedAt: c.reviewedAt ? iso(c.reviewedAt) : null, checklist: c.reviewChecklist },
            provenance: {
              generator: pick(g["generator"]), criticModel: pick(g["criticModel"]),
              promptVersion: typeof g["promptVersion"] === "string" ? g["promptVersion"] : null,
              generatedAt: typeof g["generatedAt"] === "string" ? g["generatedAt"] : null,
              candidateKey: typeof g["candidateKey"] === "string" ? g["candidateKey"] : null,
            },
          };
        }),
      };
      const contentSha256 = sha256Hex(canonicalJson(body));
      return { text: canonicalPretty({ ...body, contentSha256 }), contentSha256, filename: `${d.name}.json` };
    });
  }
}
