import { createHash } from "node:crypto";

export const sha256Hex = (data: string | Buffer): string => createHash("sha256").update(data).digest("hex");

/** Recursively key-sorted JSON value. Only JSON types are allowed; anything else is a programming error. */
export function canonicalize(value: unknown): unknown {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error("canonicalize: non-finite number");
    return value;
  }
  if (Array.isArray(value)) return value.map(canonicalize);
  if (typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value as object).sort()) {
      const v = (value as Record<string, unknown>)[key];
      if (v !== undefined) out[key] = canonicalize(v);
    }
    return out;
  }
  throw new Error("canonicalize: unsupported value");
}

/** Compact canonical form: the bytes that are hashed. */
export const canonicalJson = (value: unknown): string => JSON.stringify(canonicalize(value));
/** Human-diffable form written to eval/golden/*.json (same content, 2-space indent, trailing newline). */
export const canonicalPretty = (value: unknown): string => JSON.stringify(canonicalize(value), null, 2) + "\n";

/**
 * Hash of the set of approved cases a freeze is based on: sorted `id:revision` lines. Every edit, approval or reopen
 * changes a case revision (database trigger), so any change to the approved set changes this token.
 */
export function approvalSnapshot(rows: ReadonlyArray<{ id: string; revision: number }>): string {
  const lines = rows.map((r) => `${r.id}:${r.revision}`).sort();
  return sha256Hex(lines.join("\n"));
}

/** Same intent as the worker's `normalize_query` (NFKC, collapse whitespace, case-fold, trim edge punctuation). */
export function questionKey(text: string): string {
  const folded = text.normalize("NFKC").replace(/\s+/gu, " ").trim().toLowerCase().replace(/ß/g, "ss").replace(/ς/g, "σ");
  return folded.replace(/^[ \t.?!,;:]+|[ \t.?!,;:]+$/g, "");
}

/** Offsets in `eval_case_evidence` are Unicode code points of the parsed text (Python str indices), not UTF-16 units. */
export class CodePointText {
  private readonly cps: string[] | null;
  readonly length: number;
  constructor(private readonly text: string) {
    if (/[\ud800-\udbff]/.test(text)) {
      this.cps = Array.from(text);
      this.length = this.cps.length;
    } else {
      this.cps = null;
      this.length = text.length;
    }
  }
  slice(start: number, end: number): string {
    const s = Math.max(0, start);
    const e = Math.min(this.length, end);
    if (e <= s) return "";
    return this.cps ? this.cps.slice(s, e).join("") : this.text.slice(s, e);
  }
}
