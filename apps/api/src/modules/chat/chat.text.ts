/** Keep the public input and stored history compatible with the Python contract.
 * Python str.strip/split include NEL and U+001C..001F, but not a BOM.
 * The /u flag treats paired surrogates as one code point, preserving emoji.
 */
const SPACE = /[\p{White_Space}\u001c-\u001f]+/gu;
const EDGE_SPACE = /^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu;
const CONTROLS = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069\u2028\u2029\ud800-\udfff]/u;
const CLEAN_CONTEXT = /[\u0000-\u0008\u000b-\u000c\u000e-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069\ud800-\udfff]/gu;
export const MAX_QUESTION_CHARS = 8000;
export const MAX_HISTORY_CHARS = 1000;
export const DEFAULT_TOP_K = 5;
export const MAX_TOP_K = 20;

export function normalizeInput(value: string, max: number): string | null {
  if (value.length > max * 2) return null;
  const text = value.replace(/\r\n?/g, "\n");
  if (CONTROLS.test(text) || Array.from(text).length > max) return null;
  return text.replace(EDGE_SPACE, "") || null;
}

export function sanitizeHistory(value: string): string {
  const clean = value.replace(/\r\n?/g, "\n")
    .replace(CLEAN_CONTEXT, "")
    .replace(/[\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/gu, "")
    .replace(EDGE_SPACE, "");
  return Array.from(clean).slice(0, MAX_HISTORY_CHARS).join("").replace(EDGE_SPACE, "");
}

/** Python builds citation snippets from a prefix of cleaned passage text. */
export function normalizedEvidence(value: string): string {
  return value.replace(/\r\n?/g, "\n").replace(CLEAN_CONTEXT, "")
    .replace(EDGE_SPACE, "").replace(SPACE, " ");
}
