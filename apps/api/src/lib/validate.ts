import type { ZodType } from "zod";
import { ValidationError } from "./errors";

/**
 * Parses untrusted input with a Zod schema. Throws ValidationError (422) listing the failing
 * fields. Error messages never echo the submitted values, so passwords cannot leak into responses or logs.
 */
export function parse<T>(schema: ZodType<T>, data: unknown): T {
  const result = schema.safeParse(data ?? {});
  if (result.success) return result.data;
  throw new ValidationError(
    result.error.issues.map((i) => ({ path: i.path.map(String).join("."), message: i.message, code: i.code })),
  );
}
