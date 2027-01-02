/** Browser-facing wire contract for the evaluation API. Every response is validated here before it reaches UI state. */
import { array, bool, check, code, finite, integer, nullable, one, record, string, timestamp, uuid } from "./chat-contract.ts";

export const CASE_TYPES = ["single_hop", "multi_hop", "unanswerable"] as const;
export const REVIEW_STATUSES = ["pending", "approved", "rejected"] as const;
export type CaseType = typeof CASE_TYPES[number];
export type ReviewStatus = typeof REVIEW_STATUSES[number];
export const EVIDENCE_STATUSES = ["valid", "document_deleted", "document_unavailable", "parse_version_changed", "out_of_range", "text_mismatch", "source_unavailable"] as const;
export type EvidenceStatus = typeof EVIDENCE_STATUSES[number];

export const MIN_QUESTION = 12, MAX_QUESTION = 500, MAX_ANSWER = 1500, MAX_NOTE = 1000;
export const RECOMMENDED_GOLDEN_MIN = 40, RECOMMENDED_GOLDEN_MAX = 60;

export interface Counts { total: number; pending: number; approved: number; rejected: number }
export interface DatasetSummary {
  id: string; name: string; description: string | null; kind: "synthetic" | "golden" | "mined"; frozenAt: string | null; createdAt: string;
  lineage: string | null; version: number | null; sourceDatasetId: string | null; counts: Counts;
}
const count = (v: unknown) => integer(v, 0, 1_000_000);
const text = (v: unknown, max: number) => string(v, max);
const kind = (v: unknown) => one(v, ["synthetic", "golden", "mined"] as const);

export function parseDatasetSummary(value: unknown): DatasetSummary {
  const v = record(value, ["id", "name", "description", "kind", "frozenAt", "createdAt", "lineage", "version", "sourceDatasetId", "counts"]);
  const c = record(v.counts, ["total", "pending", "approved", "rejected"]);
  const counts = { total: count(c.total), pending: count(c.pending), approved: count(c.approved), rejected: count(c.rejected) };
  check(counts.pending + counts.approved + counts.rejected === counts.total);
  return {
    id: uuid(v.id), name: string(v.name, 200, true), description: nullable(v.description, x => text(x, 2000)), kind: kind(v.kind),
    frozenAt: nullable(v.frozenAt, timestamp), createdAt: timestamp(v.createdAt), lineage: nullable(v.lineage, x => text(x, 60)),
    version: nullable(v.version, x => integer(x, 1, 100_000)), sourceDatasetId: nullable(v.sourceDatasetId, uuid), counts,
  };
}
export interface Page<T> { items: T[]; nextCursor: string | null }
function page<T>(value: unknown, max: number, parse: (v: unknown) => T): Page<T> {
  const v = record(value, ["items", "nextCursor"]);
  return { items: array(v.items, max, parse), nextCursor: nullable(v.nextCursor, x => string(x, 300, true)) };
}
export const parseDatasetPage = (v: unknown) => page(v, 100, parseDatasetSummary);

export interface LedgerEntry { outcome: "accepted" | "rejected"; reason: string | null; count: number }
export interface GenerationProgress {
  jobId: string; status: "queued" | "running" | "succeeded" | "failed" | "cancelled"; attempts: number; maxAttempts: number; target: number | null;
  lastError: string | null; createdAt: string; finishedAt: string | null; ledger: LedgerEntry[];
}
export interface TypeStat { total: number; approved: number }
export interface DatasetDetail {
  id: string; name: string; description: string | null; kind: "synthetic" | "golden" | "mined"; createdAt: string; frozenAt: string | null;
  lineage: string | null; version: number | null; sourceDatasetId: string | null; snapshotSha256: string | null;
  stats: Counts & { byType: Record<CaseType, TypeStat> }; approvalSnapshot: string;
  generation: GenerationProgress | null;
  golden: { caseCount: number; corpusVersion: number | null; sourceDatasetName: string | null; documents: number } | null;
  goldenDescendants: Array<{ id: string; name: string; version: number; frozenAt: string }>;
}
const sha = (v: unknown) => { const s = string(v, 64, true); check(/^[0-9a-f]{64}$/.test(s)); return s; };
export function parseDatasetDetail(value: unknown): DatasetDetail {
  const v = record(value, ["id", "name", "description", "kind", "createdAt", "frozenAt", "lineage", "version", "sourceDatasetId", "snapshotSha256",
    "stats", "approvalSnapshot", "generation", "golden", "goldenDescendants"]);
  const s = record(v.stats, ["total", "pending", "approved", "rejected", "byType"]);
  const bt = record(s.byType, CASE_TYPES);
  const typeStat = (x: unknown): TypeStat => { const t = record(x, ["total", "approved"]); return { total: count(t.total), approved: count(t.approved) }; };
  const stats = { total: count(s.total), pending: count(s.pending), approved: count(s.approved), rejected: count(s.rejected),
    byType: { single_hop: typeStat(bt.single_hop), multi_hop: typeStat(bt.multi_hop), unanswerable: typeStat(bt.unanswerable) } };
  check(stats.pending + stats.approved + stats.rejected === stats.total);
  check(stats.byType.single_hop.total + stats.byType.multi_hop.total + stats.byType.unanswerable.total === stats.total);
  return {
    id: uuid(v.id), name: string(v.name, 200, true), description: nullable(v.description, x => text(x, 2000)), kind: kind(v.kind),
    createdAt: timestamp(v.createdAt), frozenAt: nullable(v.frozenAt, timestamp), lineage: nullable(v.lineage, x => text(x, 60)),
    version: nullable(v.version, x => integer(x, 1, 100_000)), sourceDatasetId: nullable(v.sourceDatasetId, uuid),
    snapshotSha256: nullable(v.snapshotSha256, sha), stats, approvalSnapshot: sha(v.approvalSnapshot),
    generation: nullable(v.generation, g => {
      const x = record(g, ["jobId", "status", "attempts", "maxAttempts", "target", "lastError", "createdAt", "finishedAt", "ledger"]);
      return {
        jobId: uuid(x.jobId), status: one(x.status, ["queued", "running", "succeeded", "failed", "cancelled"] as const),
        attempts: count(x.attempts), maxAttempts: count(x.maxAttempts), target: nullable(x.target, n => integer(n, 0, 1_000_000)),
        lastError: nullable(x.lastError, e => text(e, 600)), createdAt: timestamp(x.createdAt), finishedAt: nullable(x.finishedAt, timestamp),
        ledger: array(x.ledger, 40, e => {
          const l = record(e, ["outcome", "reason", "count"]);
          return { outcome: one(l.outcome, ["accepted", "rejected"] as const), reason: nullable(l.reason, code), count: count(l.count) };
        }),
      };
    }),
    golden: nullable(v.golden, g => {
      const x = record(g, ["caseCount", "corpusVersion", "sourceDatasetName", "documents"]);
      return { caseCount: count(x.caseCount), corpusVersion: nullable(x.corpusVersion, n => integer(n, 0, Number.MAX_SAFE_INTEGER)),
        sourceDatasetName: nullable(x.sourceDatasetName, n => text(n, 200)), documents: count(x.documents) };
    }),
    goldenDescendants: array(v.goldenDescendants, 20, g => {
      const x = record(g, ["id", "name", "version", "frozenAt"]);
      return { id: uuid(x.id), name: string(x.name, 200, true), version: integer(x.version, 1, 100_000), frozenAt: timestamp(x.frozenAt) };
    }),
  };
}

export interface CaseSummary {
  id: string; datasetId: string; caseType: CaseType; question: string; referenceAnswer: string | null; reviewStatus: ReviewStatus;
  revision: number; reviewedBy: string | null; reviewedAt: string | null; evidenceCount: number; createdAt: string;
}
const SUMMARY_KEYS = ["id", "datasetId", "caseType", "question", "referenceAnswer", "reviewStatus", "revision", "reviewedBy", "reviewedAt", "evidenceCount", "createdAt"] as const;
function summaryOf(v: Record<string, unknown>): CaseSummary {
  return {
    id: uuid(v.id), datasetId: uuid(v.datasetId), caseType: one(v.caseType, CASE_TYPES), question: string(v.question, 600, true),
    referenceAnswer: nullable(v.referenceAnswer, x => string(x, 2000, true)), reviewStatus: one(v.reviewStatus, REVIEW_STATUSES),
    revision: integer(v.revision, 1, 1_000_000), reviewedBy: nullable(v.reviewedBy, uuid), reviewedAt: nullable(v.reviewedAt, timestamp),
    evidenceCount: integer(v.evidenceCount, 0, 100), createdAt: timestamp(v.createdAt),
  };
}
export const parseCaseSummary = (value: unknown) => summaryOf(record(value, SUMMARY_KEYS));
export const parseCasePage = (v: unknown) => page(v, 100, parseCaseSummary);

export interface EvidenceItem {
  id: string; documentId: string; filename: string | null; parseVersion: string; charStart: number; charEnd: number; text: string;
  status: EvidenceStatus; before: string | null; after: string | null;
}
type Facts = Record<string, string | number | boolean | null>;
function facts(v: unknown): Facts {
  const r = record(v);
  check(Object.keys(r).length <= 24);
  const out: Facts = {};
  for (const [k, x] of Object.entries(r)) {
    check(/^[A-Za-z][A-Za-z0-9_]{0,39}$/.test(k));
    out[k] = x === null ? null : typeof x === "string" ? string(x, 200) : typeof x === "boolean" ? x : finite(x);
  }
  return out;
}
const model = (v: unknown) => { const m = record(v, ["provider", "model"]); return { provider: nullable(m.provider, x => text(x, 80)), model: nullable(m.model, x => text(x, 120)) }; };
export interface CaseDetail extends CaseSummary {
  datasetFrozen: boolean; datasetKind: string; reviewNote: string | null; reviewChecklist: Facts | null; sourceCaseId: string | null;
  evidenceShapeProblem: string | null; evidence: EvidenceItem[];
  provenance: {
    promptVersion: string | null; generatedAt: string | null; generator: ReturnType<typeof model>; criticModel: ReturnType<typeof model>;
    critic: Facts; support: Facts; retrieval: Facts; dedup: Facts; corpusVersionStart: number | null; corpusVersionAtPersist: number | null;
  };
}
export function parseCaseDetail(value: unknown): CaseDetail {
  const v = record(value, [...SUMMARY_KEYS, "datasetFrozen", "datasetKind", "reviewNote", "reviewChecklist", "sourceCaseId", "evidenceShapeProblem", "evidence", "provenance"]);
  const p = record(v.provenance, ["promptVersion", "generatedAt", "generator", "criticModel", "critic", "support", "retrieval", "dedup", "corpusVersionStart", "corpusVersionAtPersist"]);
  const base = summaryOf(v);
  const evidence = array(v.evidence, 100, e => {
    const x = record(e, ["id", "documentId", "filename", "parseVersion", "charStart", "charEnd", "text", "status", "before", "after"]);
    const item: EvidenceItem = {
      id: string(x.id, 24, true), documentId: uuid(x.documentId), filename: nullable(x.filename, f => string(f, 400)),
      parseVersion: string(x.parseVersion, 80, true), charStart: integer(x.charStart, 0, 2 ** 31), charEnd: integer(x.charEnd, 1, 2 ** 31),
      text: string(x.text, 2000, true), status: one(x.status, EVIDENCE_STATUSES), before: nullable(x.before, b => string(b, 1000)), after: nullable(x.after, a => string(a, 1000)),
    };
    check(item.charEnd > item.charStart);
    return item;
  });
  check(evidence.length === base.evidenceCount);
  return {
    ...base, datasetFrozen: bool(v.datasetFrozen), datasetKind: string(v.datasetKind, 20, true), reviewNote: nullable(v.reviewNote, n => string(n, 1200)),
    reviewChecklist: nullable(v.reviewChecklist, facts), sourceCaseId: nullable(v.sourceCaseId, uuid),
    evidenceShapeProblem: nullable(v.evidenceShapeProblem, code), evidence,
    provenance: {
      promptVersion: nullable(p.promptVersion, x => text(x, 40)), generatedAt: nullable(p.generatedAt, x => text(x, 64)),
      generator: model(p.generator), criticModel: model(p.criticModel), critic: facts(p.critic), support: facts(p.support), retrieval: facts(p.retrieval), dedup: facts(p.dedup),
      corpusVersionStart: nullable(p.corpusVersionStart, n => integer(n, 0, Number.MAX_SAFE_INTEGER)),
      corpusVersionAtPersist: nullable(p.corpusVersionAtPersist, n => integer(n, 0, Number.MAX_SAFE_INTEGER)),
    },
  };
}

export interface PromoteResult { id: string; name: string; version: number; caseCount: number; lineage: string; sourceDatasetId: string; snapshotSha256: string }
export function parsePromoteResult(value: unknown): PromoteResult {
  const v = record(value, ["id", "name", "version", "caseCount", "lineage", "sourceDatasetId", "snapshotSha256"]);
  return { id: uuid(v.id), name: string(v.name, 200, true), version: integer(v.version, 1, 100_000), caseCount: integer(v.caseCount, 1, 5000),
    lineage: string(v.lineage, 60, true), sourceDatasetId: uuid(v.sourceDatasetId), snapshotSha256: sha(v.snapshotSha256) };
}

/** Problem details the API attaches to 409s the UI can explain (never raw server text). */
export interface Problem { caseId?: string; evidenceId?: string; problem?: string; status?: string }
export function parseProblems(value: unknown): Problem[] {
  return array(value, 50, p => {
    const x = record(p);
    const out: Problem = {};
    if (x.caseId !== undefined) out.caseId = uuid(x.caseId);
    if (x.evidenceId !== undefined) out.evidenceId = string(x.evidenceId, 24, true);
    if (x.problem !== undefined) out.problem = code(x.problem);
    if (x.status !== undefined) out.status = code(x.status);
    return out;
  });
}

/** The file a golden export produces. Only the parts the UI relies on are checked structurally; the hash covers the rest. */
export interface GoldenExport { text: string; contentSha256: string; caseCount: number; name: string }
