import { z } from "zod";
import { DEFAULT_TOP_K, MAX_QUESTION_CHARS, MAX_TOP_K, normalizeInput } from "./chat.text";

const id = z.uuid().refine(x => x !== "00000000-0000-0000-0000-000000000000").transform(x => x.toLowerCase());
const input = (max: number) => z.string().max(max * 2).transform((value, ctx) => {
  const normalized = normalizeInput(value, max);
  if (normalized === null) {
    ctx.addIssue({ code: "custom", message: "Invalid or empty text." });
    return z.NEVER;
  }
  return normalized;
});

export const conversationParams = z.strictObject({ cid: id });
export const messageParams = z.strictObject({ cid: id, mid: id });
export const createConversationBody = z.strictObject({
  title: input(120).refine(t => !t.includes("\n"), "Title must be on one line.").optional(),
});
export const sendMessageBody = z.strictObject({
  id,
  content: input(MAX_QUESTION_CHARS),
  pipeline: z.strictObject({ topK: z.number().int().min(1).max(MAX_TOP_K) }).optional(),
}).transform(({ id, content, pipeline }) => ({ id, content, topK: pipeline?.topK ?? DEFAULT_TOP_K }));
export type SendMessage = z.output<typeof sendMessageBody>;
export const conversationListQuery = z.strictObject({ limit: z.coerce.number().int().min(1).max(100).default(50) });
export const turnListQuery = z.strictObject({ limit: z.coerce.number().int().min(1).max(100).default(50) });
