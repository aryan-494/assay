import { sql } from "drizzle-orm";
import type { Tx } from "../../db/client";
import { NotFoundError } from "../../lib/errors";
import type { DocRow, EvidenceRow } from "./eval.evidence";
import { docFingerprint } from "./eval.evidence";

/** `IN (...)` list; drizzle expands a JS array into separate parameters, so `= ANY(array)` is not usable. */
export const inList = (ids: readonly string[]) => sql.join(ids.map((i) => sql`${i}`), sql`, `);
export const rowsOf = <T>(res: unknown): T[] => (res as { rows: T[] }).rows;

export interface DatasetRow {
  id: string; workspaceId: string; name: string; description: string | null; kind: string;
  createdBy: string; frozenAt: Date | null; createdAt: Date; createdAtText: string;
  lineage: string | null; version: number | null; sourceDatasetId: string | null; frozenBy: string | null;
  freezeManifest: Record<string, unknown> | null; snapshotSha256: string | null;
}
export interface CaseRow {
  id: string; datasetId: string; caseType: string; question: string; referenceAnswer: string | null;
  reviewStatus: string; revision: number; reviewedBy: string | null; reviewedAt: Date | null;
  reviewChecklist: Record<string, unknown> | null; reviewNote: string | null; sourceCaseId: string | null;
  generation: Record<string, unknown> | null; createdAt: Date; createdAtText: string; evidenceCount: number;
}

const DATASET_COLS = sql`id, workspace_id AS "workspaceId", name, description, kind, created_by AS "createdBy", frozen_at AS "frozenAt",
  created_at AS "createdAt", created_at::text AS "createdAtText", lineage, version, source_dataset_id AS "sourceDatasetId",
  frozen_by AS "frozenBy", freeze_manifest AS "freezeManifest", snapshot_sha256 AS "snapshotSha256"`;
export const CASE_COLS = sql`c.id, c.dataset_id AS "datasetId", c.case_type AS "caseType", c.question, c.reference_answer AS "referenceAnswer",
  c.review_status AS "reviewStatus", c.revision, c.reviewed_by AS "reviewedBy", c.reviewed_at AS "reviewedAt",
  c.review_checklist AS "reviewChecklist", c.review_note AS "reviewNote", c.source_case_id AS "sourceCaseId",
  c.generation, c.created_at AS "createdAt", c.created_at::text AS "createdAtText",
  (SELECT count(*)::int FROM eval_case_evidence e WHERE e.case_id = c.id) AS "evidenceCount"`;

export type Lock = "share" | "update" | undefined;
const lockSql = (l: Lock) => (l === "share" ? sql` FOR SHARE` : l === "update" ? sql` FOR UPDATE` : sql``);

export async function getDataset(tx: Tx, ws: string, id: string, lock?: Lock): Promise<DatasetRow> {
  const r = rowsOf<DatasetRow>(await tx.execute(sql`SELECT ${DATASET_COLS} FROM eval_datasets WHERE id = ${id} AND workspace_id = ${ws}${lockSql(lock)}`))[0];
  if (!r) throw new NotFoundError("Dataset not found.");
  return r;
}

export async function getCase(tx: Tx, ws: string, datasetId: string, caseId: string, lock?: Lock): Promise<CaseRow> {
  const r = rowsOf<CaseRow>(await tx.execute(sql`SELECT ${CASE_COLS} FROM eval_cases c
    WHERE c.id = ${caseId} AND c.dataset_id = ${datasetId} AND c.workspace_id = ${ws}${lockSql(lock)}`))[0];
  if (!r) throw new NotFoundError("Case not found.");
  return r;
}

export async function evidenceFor(tx: Tx, caseIds: string[]): Promise<Map<string, EvidenceRow[]>> {
  const out = new Map<string, EvidenceRow[]>();
  if (!caseIds.length) return out;
  const rows = rowsOf<EvidenceRow & { caseId: string }>(await tx.execute(sql`SELECT id::text, case_id AS "caseId", document_id AS "documentId",
    parse_version AS "parseVersion", char_start AS "charStart", char_end AS "charEnd", evidence_text AS "evidenceText"
    FROM eval_case_evidence WHERE case_id IN (${inList(caseIds)}) ORDER BY id`));
  for (const r of rows) {
    const { caseId, ...e } = r;
    (out.get(caseId) ?? out.set(caseId, []).get(caseId)!).push(e);
  }
  return out;
}

export async function docsFor(tx: Tx, ws: string, ids: string[]): Promise<Map<string, DocRow>> {
  const out = new Map<string, DocRow>();
  if (!ids.length) return out;
  const rows = rowsOf<DocRow>(await tx.execute(sql`SELECT id, filename, status, deleted_at AS "deletedAt", parsed_text_key AS "parsedTextKey",
    parse_version AS "parseVersion", encode(content_sha256, 'hex') AS sha256
    FROM documents WHERE workspace_id = ${ws} AND id IN (${inList([...new Set(ids)])})`));
  for (const r of rows) out.set(r.id, r);
  return out;
}

/** What a check depends on: the spans themselves plus the identity of each document's parsed text. */
export function evidenceFingerprint(evidence: readonly EvidenceRow[], docs: ReadonlyMap<string, DocRow>): string {
  const spans = evidence.map((e) => `${e.id}:${e.documentId}:${e.charStart}:${e.charEnd}:${e.parseVersion}`).join(",");
  const ds = [...new Set(evidence.map((e) => e.documentId))].sort().map((id) => `${id}=${docFingerprint(docs.get(id))}`).join(",");
  return `${spans}#${ds}`;
}

/** single_hop needs exactly one span, multi_hop at least two, unanswerable none. */
export function evidenceShapeProblem(caseType: string, n: number): string | null {
  if (caseType === "single_hop") return n === 1 ? null : "single_hop_needs_one_span";
  if (caseType === "multi_hop") return n >= 2 ? null : "multi_hop_needs_two_spans";
  if (caseType === "unanswerable") return n === 0 ? null : "unanswerable_has_evidence";
  return "unknown_case_type";
}
