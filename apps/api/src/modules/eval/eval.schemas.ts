import { z } from "zod";

export const CASE_TYPES = ["single_hop", "multi_hop", "unanswerable"] as const;
export const REVIEW_STATUSES = ["pending", "approved", "rejected"] as const;
export type CaseType = (typeof CASE_TYPES)[number];
export type ReviewStatus = (typeof REVIEW_STATUSES)[number];

// Same limits as the generator (apps/ai testgen schemas): a reviewer cannot save what the pipeline would refuse.
export const MIN_QUESTION_CHARS = 12;
export const MAX_QUESTION_CHARS = 500;
export const MAX_ANSWER_CHARS = 1500;
export const MAX_NOTE_CHARS = 1000;

const CONTROL = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u2028\u2029\ud800-\udfff]/u;

const text = (max: number, opts: { min?: number; multiline?: boolean } = {}) =>
  z
    .string()
    .transform((s) => s.trim())
    .pipe(
      z
        .string()
        .min(opts.min ?? 1)
        .max(max)
        .refine((s) => !CONTROL.test(s) && (opts.multiline || !/[\r\n]/.test(s)), "contains control characters"),
    );

export const idParams = z.object({ id: z.uuid() }); // not strict: mergeParams also carries :ws
export const caseParams = z.object({ id: z.uuid(), caseId: z.uuid() });

export const listDatasetsQuery = z.strictObject({
  limit: z.coerce.number().int().min(1).max(100).default(50),
  cursor: z.string().max(300).optional(),
});
export const listCasesQuery = z.strictObject({
  limit: z.coerce.number().int().min(1).max(100).default(25),
  cursor: z.string().max(300).optional(),
  status: z.enum(REVIEW_STATUSES).optional(),
  type: z.enum(CASE_TYPES).optional(),
});

const revision = z.number().int().min(1).max(1_000_000);

export const editCaseBody = z
  .strictObject({
    revision,
    question: text(MAX_QUESTION_CHARS, { min: MIN_QUESTION_CHARS }).optional(),
    referenceAnswer: text(MAX_ANSWER_CHARS, { multiline: true }).nullable().optional(),
    caseType: z.enum(["single_hop", "multi_hop"]).optional(),
    reviewNote: text(MAX_NOTE_CHARS, { multiline: true }).nullable().optional(),
  })
  .refine((b) => Object.keys(b).length > 1, "Provide at least one field to change.");

/** Every item must be literally `true`: approving is an explicit statement about each review question. */
const yes = z.literal(true);
export const answerableChecklist = z.strictObject({
  questionClear: yes, // clear, self-contained, relevant to the corpus
  answerCorrect: yes, // reference answer is correct and fully supported by the evidence
  evidenceValid: yes, // the highlighted spans are the right passages, exactly as in the source
  typeCorrect: yes, // single-hop vs multi-hop classification is right
});
export const unanswerableChecklist = z.strictObject({
  questionClear: yes,
  genuinelyUnanswerable: yes, // the corpus does not contain the answer (reviewer checked the documents)
  typeCorrect: yes,
});
export type Checklist = Record<string, true>;

export const approveBody = z.strictObject({
  revision,
  checklist: z.record(z.string().max(40), z.boolean()).refine((o) => Object.keys(o).length <= 8, "too many items"),
  reviewNote: text(MAX_NOTE_CHARS, { multiline: true }).nullable().optional(),
});
export const rejectBody = z.strictObject({
  revision,
  reason: text(MAX_NOTE_CHARS, { multiline: true }).nullable().optional(),
});
export const reopenBody = z.strictObject({ revision });

export const promoteBody = z.strictObject({
  lineage: z.string().regex(/^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$/, "lowercase letters, digits and hyphens, 3-40 characters"),
  /** From the dataset detail the person reviewed. A different approved set at freeze time is refused. */
  approvalSnapshot: z.string().regex(/^[0-9a-f]{64}$/),
  expectedApproved: z.number().int().min(1).max(5000),
  confirm: z.literal(true),
});
