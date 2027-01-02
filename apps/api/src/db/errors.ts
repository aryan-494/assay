/** Drizzle >= 0.44 wraps driver errors in DrizzleQueryError; the pg error sits in `.cause`. */
function pgErrorOf(err: unknown): { code?: string; constraint?: string } | undefined {
  let cur: any = err;
  for (let i = 0; i < 3 && cur; i++) {
    if (typeof cur.code === "string" && /^[0-9A-Z]{5}$/.test(cur.code)) return cur;
    cur = cur.cause;
  }
  return undefined;
}

/** True for a unique-constraint violation, optionally for one named constraint. */
export function isUniqueViolation(err: unknown, constraint?: string): boolean {
  const e = pgErrorOf(err);
  return e?.code === "23505" && (constraint === undefined || e.constraint === constraint);
}

/** SQLSTATE of a Postgres error (also when wrapped by Drizzle), e.g. the Day 15 EF00x invariants. */
export function pgCodeOf(err: unknown): string | undefined {
  return pgErrorOf(err)?.code;
}
