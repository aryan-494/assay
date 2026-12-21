import { z } from "zod";

export const documentIdParams = z.object({ id: z.uuid() });

export const listDocumentsQuery = z.strictObject({
  limit: z.coerce.number().int().min(1).max(100).default(50),
  cursor: z.string().max(200).optional(),
  status: z.enum(["uploaded", "processing", "ready", "failed"]).optional(),
});

/** Keyset cursor: the last row's raw created_at string (microsecond precision kept) and id. */
export function encodeCursor(createdAt: string, id: string): string {
  return Buffer.from(JSON.stringify([createdAt, id])).toString("base64url");
}

export function decodeCursor(cursor: string): { createdAt: string; id: string } | null {
  try {
    const [createdAt, id] = JSON.parse(Buffer.from(cursor, "base64url").toString("utf8")) as [unknown, unknown];
    if (typeof createdAt !== "string" || typeof id !== "string") return null;
    if (!z.iso.datetime({ offset: true }).safeParse(createdAt.replace(" ", "T")).success && Number.isNaN(Date.parse(createdAt))) return null;
    if (!z.uuid().safeParse(id).success) return null;
    return { createdAt, id };
  } catch {
    return null;
  }
}
