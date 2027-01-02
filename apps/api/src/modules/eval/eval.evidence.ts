import type { ObjectStorage } from "../../lib/storage";
import { ObjectTooLargeError } from "../../lib/storage";
import { StorageUnavailableError } from "../documents/documents.errors";
import { CodePointText } from "./eval.canonical";

/** Parsed document text is plain UTF-8; refuse to load anything absurd into memory. */
export const MAX_PARSED_TEXT_BYTES = 32 * 1024 * 1024;
export const CONTEXT_CHARS = 200;

export type EvidenceStatus =
  | "valid"
  | "document_deleted"
  | "document_unavailable" // no parsed text (failed, still processing, or never parsed)
  | "parse_version_changed"
  | "out_of_range"
  | "text_mismatch"
  | "source_unavailable"; // storage outage or object missing/too large: cannot be confirmed either way

export interface EvidenceRow {
  id: string; // bigserial as string
  documentId: string;
  parseVersion: string;
  charStart: number;
  charEnd: number;
  evidenceText: string;
}
export interface DocRow {
  id: string;
  filename: string;
  status: string;
  deletedAt: Date | null;
  parsedTextKey: string | null;
  parseVersion: string | null;
  sha256: string; // hex of the uploaded bytes
}
export interface InspectedEvidence extends EvidenceRow {
  filename: string | null;
  status: EvidenceStatus;
  before: string | null;
  after: string | null;
}

/** Identity of the text a span was checked against. If it changes between check and write, the check is void. */
export const docFingerprint = (d: DocRow | undefined): string =>
  d ? `${d.deletedAt ? "deleted" : "live"}|${d.parsedTextKey ?? ""}|${d.parseVersion ?? ""}|${d.sha256}` : "missing";

type Loaded = CodePointText | "unavailable";

/** Loads each document's parsed text at most once per inspection. */
export class TextLoader {
  private cache = new Map<string, Promise<Loaded>>();
  constructor(private readonly storage: ObjectStorage) {}
  load(doc: DocRow): Promise<Loaded> {
    let p = this.cache.get(doc.id);
    if (!p) {
      p = (async (): Promise<Loaded> => {
        try {
          const bytes = await this.storage.getBytes(doc.parsedTextKey!, MAX_PARSED_TEXT_BYTES);
          if (!bytes) return "unavailable";
          return new CodePointText(new TextDecoder("utf-8").decode(bytes));
        } catch (err) {
          if (err instanceof StorageUnavailableError || err instanceof ObjectTooLargeError) return "unavailable";
          throw err;
        }
      })();
      this.cache.set(doc.id, p);
    }
    return p;
  }
}

/**
 * Checks every span against the CURRENT parsed text of its document. Never trusts chunk ids or stored offsets alone:
 * the stored quote must equal the text found at the stored offsets.
 */
export async function inspectEvidence(
  rows: readonly EvidenceRow[],
  docs: ReadonlyMap<string, DocRow>,
  loader: TextLoader,
  opts: { context: boolean },
): Promise<InspectedEvidence[]> {
  const out: InspectedEvidence[] = [];
  for (const r of rows) {
    const doc = docs.get(r.documentId);
    const base = { ...r, filename: doc?.filename ?? null, before: null, after: null };
    if (!doc || doc.deletedAt) { out.push({ ...base, status: "document_deleted" }); continue; }
    if (!doc.parsedTextKey || !doc.parseVersion) { out.push({ ...base, status: "document_unavailable" }); continue; }
    if (doc.parseVersion !== r.parseVersion) { out.push({ ...base, status: "parse_version_changed" }); continue; }
    const text = await loader.load(doc);
    if (text === "unavailable") { out.push({ ...base, status: "source_unavailable" }); continue; }
    if (r.charStart < 0 || r.charEnd > text.length || r.charEnd <= r.charStart) { out.push({ ...base, status: "out_of_range" }); continue; }
    if (text.slice(r.charStart, r.charEnd) !== r.evidenceText) { out.push({ ...base, status: "text_mismatch" }); continue; }
    out.push({
      ...base,
      status: "valid",
      before: opts.context ? text.slice(r.charStart - CONTEXT_CHARS, r.charStart) : null,
      after: opts.context ? text.slice(r.charEnd, r.charEnd + CONTEXT_CHARS) : null,
    });
  }
  return out;
}
