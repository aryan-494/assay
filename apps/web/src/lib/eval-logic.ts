/** Pure evaluation-UI rules. No React, no network: everything here is unit-tested under `node --test`. */
import { check, ProtocolError } from "./chat-contract.ts";
import {
  MAX_ANSWER, MAX_NOTE, MAX_QUESTION, MIN_QUESTION, RECOMMENDED_GOLDEN_MAX, RECOMMENDED_GOLDEN_MIN,
  type CaseType, type DatasetDetail, type EvidenceItem, type EvidenceStatus, type GoldenExport, type ReviewStatus,
} from "./eval-contract.ts";

export const CASE_TYPE_LABEL: Record<CaseType, string> = { single_hop: "Single-hop", multi_hop: "Multi-hop", unanswerable: "Unanswerable" };
export const STATUS_LABEL: Record<ReviewStatus, string> = { pending: "Pending review", approved: "Approved", rejected: "Rejected" };

export interface ChecklistItem { key: string; label: string }
const ANSWERABLE: readonly ChecklistItem[] = [
  { key: "questionClear", label: "The question is clear, self-contained and relevant to the documents." },
  { key: "answerCorrect", label: "The reference answer is correct and fully supported by the evidence." },
  { key: "evidenceValid", label: "The highlighted evidence is the right passage and matches the source document." },
  { key: "typeCorrect", label: "The single-hop / multi-hop classification is correct." },
];
const UNANSWERABLE: readonly ChecklistItem[] = [
  { key: "questionClear", label: "The question is clear, self-contained and relevant to the documents." },
  { key: "genuinelyUnanswerable", label: "I checked the documents: the corpus genuinely does not answer this question." },
  { key: "typeCorrect", label: "This is correctly classified as unanswerable." },
];
export const checklistFor = (type: CaseType): readonly ChecklistItem[] => (type === "unanswerable" ? UNANSWERABLE : ANSWERABLE);
export const checklistComplete = (type: CaseType, state: Readonly<Record<string, boolean>>): boolean =>
  checklistFor(type).every(i => state[i.key] === true);
/** The exact body the API accepts: every item `true`, nothing else. Only available when the reviewer ticked them all. */
export function checklistPayload(type: CaseType, state: Readonly<Record<string, boolean>>): Record<string, boolean> {
  check(checklistComplete(type, state));
  return Object.fromEntries(checklistFor(type).map(i => [i.key, true]));
}

export const EVIDENCE_MESSAGE: Record<EvidenceStatus, string> = {
  valid: "Matches the current source text exactly.",
  document_deleted: "The source document was deleted. This evidence cannot be confirmed.",
  document_unavailable: "The source document has no parsed text right now.",
  parse_version_changed: "The document was re-parsed. Offsets may no longer line up.",
  out_of_range: "The span lies outside the current document text.",
  text_mismatch: "The text at these offsets differs from the stored evidence.",
  source_unavailable: "The source text could not be read just now. Try again shortly.",
};
export const allEvidenceValid = (evidence: readonly EvidenceItem[]): boolean => evidence.every(e => e.status === "valid");

/** Three parts of an evidence excerpt for display: context, the exact span, context. Rendered as plain text by the caller. */
export function evidenceSegments(e: EvidenceItem): { before: string; match: string; after: string } {
  return { before: e.before ?? "", match: e.text, after: e.after ?? "" };
}

const CONTROL = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u2028\u2029]/u;
export interface Draft { question: string; referenceAnswer: string; caseType: CaseType; reviewNote: string }
export type DraftErrors = Partial<Record<"question" | "referenceAnswer" | "caseType" | "reviewNote", string>>;
/** Client-side mirror of the server's edit limits, so the form explains problems before a round trip. The server still decides. */
export function validateDraft(original: CaseType, draft: Draft, evidenceCount: number): DraftErrors {
  const errors: DraftErrors = {};
  const q = draft.question.trim(), a = draft.referenceAnswer.trim();
  if (q.length < MIN_QUESTION) errors.question = `Write at least ${MIN_QUESTION} characters.`;
  else if (q.length > MAX_QUESTION) errors.question = `Keep it under ${MAX_QUESTION} characters.`;
  else if (CONTROL.test(q) || /[\r\n]/.test(q)) errors.question = "Use a single line of plain text.";
  if (original === "unanswerable") {
    if (a) errors.referenceAnswer = "An unanswerable case has no reference answer.";
  } else if (!a) errors.referenceAnswer = "A reference answer is required.";
  else if (a.length > MAX_ANSWER) errors.referenceAnswer = `Keep it under ${MAX_ANSWER} characters.`;
  else if (CONTROL.test(a)) errors.referenceAnswer = "Remove control characters.";
  if (draft.reviewNote.trim().length > MAX_NOTE) errors.reviewNote = `Keep notes under ${MAX_NOTE} characters.`;
  if (original !== "unanswerable") {
    if (draft.caseType === "unanswerable") errors.caseType = "Choose single-hop or multi-hop.";
    else if (draft.caseType === "single_hop" && evidenceCount !== 1) errors.caseType = "Single-hop needs exactly one evidence span.";
    else if (draft.caseType === "multi_hop" && evidenceCount < 2) errors.caseType = "Multi-hop needs at least two evidence spans.";
  }
  return errors;
}
export const draftChanged = (a: Draft, b: Draft): boolean =>
  a.question.trim() !== b.question.trim() || a.referenceAnswer.trim() !== b.referenceAnswer.trim() || a.caseType !== b.caseType || a.reviewNote.trim() !== b.reviewNote.trim();

export const LINEAGE_RE = /^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$/;
export function suggestLineage(name: string): string {
  const s = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 32).replace(/-+$/g, "");
  return LINEAGE_RE.test(s) ? s : "golden-set";
}
export interface FreezeReadiness { canFreeze: boolean; blocking: string[]; warnings: string[] }
export function freezeReadiness(d: DatasetDetail, role: string): FreezeReadiness {
  const blocking: string[] = [], warnings: string[] = [];
  if (role !== "admin" && role !== "owner") blocking.push("Only a workspace admin or owner can freeze a golden dataset.");
  if (d.kind !== "synthetic") blocking.push("Only a candidate (synthetic) dataset can be promoted.");
  if (d.frozenAt) blocking.push("This dataset is already frozen.");
  if (d.stats.approved < 1) blocking.push("Approve at least one case first.");
  if (d.stats.approved > 0 && d.stats.approved < RECOMMENDED_GOLDEN_MIN)
    warnings.push(`Only ${d.stats.approved} approved. The recommended golden set has ${RECOMMENDED_GOLDEN_MIN}-${RECOMMENDED_GOLDEN_MAX} reviewed cases.`);
  if (d.stats.approved > RECOMMENDED_GOLDEN_MAX) warnings.push(`${d.stats.approved} approved is more than the recommended ${RECOMMENDED_GOLDEN_MAX}.`);
  if (d.stats.pending > 0) warnings.push(`${d.stats.pending} case${d.stats.pending === 1 ? " is" : "s are"} still pending and will not be included.`);
  return { canFreeze: blocking.length === 0, blocking, warnings };
}
export function typeDistribution(d: DatasetDetail) {
  return (Object.keys(CASE_TYPE_LABEL) as CaseType[]).map(type => ({
    type, label: CASE_TYPE_LABEL[type], total: d.stats.byType[type].total, approved: d.stats.byType[type].approved,
    share: d.stats.total ? d.stats.byType[type].total / d.stats.total : 0,
  }));
}
export const reviewedShare = (d: DatasetDetail): number => (d.stats.total ? (d.stats.approved + d.stats.rejected) / d.stats.total : 0);
export const percent = (x: number): string => Math.round(x * 100) + "%";

/** Human wording for the codes the API attaches to 409 problem lists. */
export const PROBLEM_LABEL: Record<string, string> = {
  duplicate_question: "duplicates another approved question", missing_reference_answer: "has no reference answer",
  single_hop_needs_one_span: "single-hop needs exactly one evidence span", multi_hop_needs_two_spans: "multi-hop needs two or more evidence spans",
  unanswerable_has_evidence: "an unanswerable case must have no evidence",
  evidence_text_mismatch: "evidence text no longer matches the source", evidence_document_deleted: "source document was deleted",
  evidence_document_unavailable: "source document has no parsed text", evidence_parse_version_changed: "source document was re-parsed",
  evidence_out_of_range: "evidence lies outside the document", evidence_source_unavailable: "source text could not be read",
};
export const problemLabel = (p: string): string => (Object.hasOwn(PROBLEM_LABEL, p) ? PROBLEM_LABEL[p]! : "needs attention");

// ---------------------------------------------------------------- golden export
/** Same canonical form as the server: keys sorted recursively, no whitespace. The hash covers everything but `contentSha256`. */
export function canonicalize(value: unknown): unknown {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") { check(Number.isFinite(value)); return value; }
  if (Array.isArray(value)) return value.map(canonicalize);
  check(typeof value === "object");
  const out: Record<string, unknown> = {};
  for (const key of Object.keys(value as object).sort()) {
    const v = (value as Record<string, unknown>)[key];
    if (v !== undefined) out[key] = canonicalize(v);
  }
  return out;
}
export const canonicalJson = (value: unknown): string => JSON.stringify(canonicalize(value));
export async function sha256Hex(text: string): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, "0")).join("");
}
/** Parses and integrity-checks a downloaded golden file before the browser offers it as a download. */
export async function verifyGoldenExport(raw: string): Promise<GoldenExport> {
  let doc: Record<string, unknown>;
  try { doc = JSON.parse(raw) as Record<string, unknown>; } catch { throw new ProtocolError(); }
  check(doc && typeof doc === "object" && !Array.isArray(doc));
  check(doc.format === "assay.golden" && doc.formatVersion === 1);
  const { contentSha256, ...rest } = doc;
  check(typeof contentSha256 === "string" && /^[0-9a-f]{64}$/.test(contentSha256));
  check(await sha256Hex(canonicalJson(rest)) === contentSha256);
  check(Array.isArray(doc.cases) && doc.cases.length >= 1 && doc.cases.length <= 5000);
  const ds = doc.dataset as Record<string, unknown> | undefined;
  check(ds && typeof ds.name === "string" && /^[a-z0-9][a-z0-9.-]{1,60}$/.test(ds.name) && ds.caseCount === doc.cases.length);
  return { text: raw, contentSha256, caseCount: doc.cases.length, name: ds.name };
}
