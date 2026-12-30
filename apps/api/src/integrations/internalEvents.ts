/** Decode only the exact, verified-only internal query protocol. */
import { createHash } from "node:crypto";
import type { SseFrame } from "../lib/sse";

const NAMESPACE = Buffer.from("c5d6e0923f41472888ff9b9a4e61d387", "hex");
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const NIL = "00000000-0000-0000-0000-000000000000";
const CHITCHAT = "Hello! I answer questions using the documents in your workspace. Ask me something about them.";
const MAX_EVENTS = 512;
const NODES = ["classify", "rewrite", "retrieve", "grade", "evidence", "generate", "verify", "finalize"] as const;
const ROUTES = ["in_scope", "chitchat", "unsafe", null] as const;
const REFUSALS = [
  "no_evidence", "insufficient_evidence", "insufficient_context", "uncited_answer",
  "provider_blocked", "unsafe", "ungrounded", "unverifiable",
] as const;
const ERRORS = [
  "cancelled", "llm_config", "llm_unavailable", "llm_timeout", "llm_blocked",
  "llm_bad_response", "llm_error", "agent_budget_exhausted", "evidence_integrity",
  "retrieval_failed", "run_persistence_failed", "verification_incomplete",
  "internal_error", "deadline_exceeded", "upstream_truncated",
] as const;

export type NodeName = typeof NODES[number];
export type RefusalReason = typeof REFUSALS[number];
export type ErrorCode = typeof ERRORS[number];
export type Route = typeof ROUTES[number];

export interface InternalCitation {
  ordinal: number;
  chunkId: string;
  documentId: string;
  filename: string;
  pageStart: number | null;
  pageEnd: number | null;
  snippet: string;
  score: number;
}

export interface InternalFinal {
  runId: string;
  answer: string;
  refused: boolean;
  refusalReason: RefusalReason | null;
  grounded: boolean | null;
  regenerations: number;
  truncated: boolean;
  route: Route;
  latencyMs: number;
  citations: InternalCitation[];
}

export type InternalEvent =
  | { name: "run.started"; data: { runId: string; cache: "none" } }
  | { name: "step.started"; data: { node: NodeName } }
  | { name: "step.completed"; data: { node: NodeName; durationMs: number; summary: Record<string, never> } }
  | { name: "final"; data: InternalFinal }
  | { name: "error"; data: { code: ErrorCode; message: string } };

export type InternalTerminal = Extract<InternalEvent, { name: "final" | "error" }>;

export class InternalProtocolError extends Error {
  constructor() {
    super("Invalid internal query protocol.");
    this.name = "InternalProtocolError";
  }
}

function requireValue(condition: unknown): asserts condition {
  if (!condition) throw new InternalProtocolError();
}

function uuid(value: unknown): string {
  requireValue(typeof value === "string" && value.length === 36 && UUID.test(value) && value !== NIL);
  return value;
}

/** Same UUIDv5 namespace/name as Python agent.runs.run_id_for. */
export function queryRunIdFor(workspaceId: string, requestId: string): string {
  const name = uuid(workspaceId.toLowerCase()) + ":" + uuid(requestId.toLowerCase());
  const bytes = createHash("sha1").update(NAMESPACE).update(name, "utf8").digest().subarray(0, 16);
  bytes[6] = (bytes[6]! & 0x0f) | 0x50;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const h = bytes.toString("hex");
  return [h.slice(0, 8), h.slice(8, 12), h.slice(12, 16), h.slice(16, 20), h.slice(20)].join("-");
}

/** JSON.parse is authoritative for syntax. Also reject duplicate decoded keys
 * and excessive nesting before trusting any parsed object. The scan is
 * iterative and linear, including escaped quotes and escaped key names.
 */
function uniqueJson(raw: string): unknown {
  try {
    const value: unknown = JSON.parse(raw);
    const levels: (Set<string> | null)[] = [];
    for (let i = 0; i < raw.length; i++) {
      const symbol = raw[i];
      if (symbol === "{" || symbol === "[") {
        levels.push(symbol === "{" ? new Set() : null);
        requireValue(levels.length <= 16);
      } else if (symbol === "}" || symbol === "]") {
        levels.pop();
      } else if (symbol === '"') {
        const start = i;
        while (++i < raw.length) {
          if (raw[i] === "\\") i++;
          else if (raw[i] === '"') break;
        }
        let next = i + 1;
        while (next < raw.length && /[ \t\r\n]/.test(raw[next]!)) next++;
        if (raw[next] === ":") {
          const keys = levels.at(-1);
          requireValue(keys instanceof Set);
          const key: string = JSON.parse(raw.slice(start, i + 1));
          requireValue(!keys.has(key));
          keys.add(key);
        }
      }
    }
    return value;
  } catch {
    throw new InternalProtocolError();
  }
}

function object(value: unknown, fields: readonly string[]): Record<string, unknown> {
  requireValue(typeof value === "object" && value !== null && !Array.isArray(value));
  const record = value as Record<string, unknown>;
  requireValue(Object.keys(record).length === fields.length && fields.every(key => Object.hasOwn(record, key)));
  return record;
}

function text(value: unknown, maxChars: number, nonempty = false): string {
  requireValue(typeof value === "string" && value.length <= 2 * maxChars && (!nonempty || value.trim().length > 0));
  let count = 0;
  // Count Unicode code points, like Python, not JS UTF-16 code units.
  for (const char of value) {
    const cp = char.codePointAt(0)!;
    requireValue(++count <= maxChars && cp !== 0 && !(cp >= 0xd800 && cp <= 0xdfff));
  }
  return value;
}

function integer(value: unknown, min: number, max: number): number {
  requireValue(typeof value === "number" && Number.isInteger(value) && value >= min && value <= max);
  return value;
}

function bool(value: unknown): boolean {
  requireValue(typeof value === "boolean");
  return value;
}

function oneOf<T>(value: unknown, allowed: readonly T[]): T {
  requireValue(allowed.includes(value as T));
  return value as T;
}

function nullable<T>(value: unknown, parse: (value: unknown) => T): T | null {
  return value === null ? null : parse(value);
}

function citation(value: unknown): InternalCitation {
  const c = object(value, ["ordinal", "chunkId", "documentId", "filename", "pageStart", "pageEnd", "snippet", "score"]);
  const pageStart = nullable(c.pageStart, v => integer(v, 0, 100_000));
  const pageEnd = nullable(c.pageEnd, v => integer(v, 0, 100_000));
  requireValue(pageStart === null || pageEnd === null || pageStart <= pageEnd);
  requireValue(typeof c.score === "number" && Number.isFinite(c.score));
  return {
    ordinal: integer(c.ordinal, 1, 20),
    chunkId: uuid(c.chunkId),
    documentId: uuid(c.documentId),
    filename: text(c.filename, 255, true),
    pageStart, pageEnd,
    snippet: text(c.snippet, 240),
    score: c.score,
  };
}

export function validateInternalFinal(value: unknown): InternalFinal {
  const f = object(value, ["runId", "answer", "refused", "refusalReason", "grounded", "regenerations",
    "truncated", "route", "latencyMs", "citations"]);
  requireValue(Array.isArray(f.citations) && f.citations.length <= 20);
  const result: InternalFinal = {
    runId: uuid(f.runId),
    answer: text(f.answer, 100_000, true),
    refused: bool(f.refused),
    refusalReason: nullable(f.refusalReason, v => oneOf(v, REFUSALS)),
    grounded: nullable(f.grounded, bool),
    regenerations: integer(f.regenerations, 0, 2),
    truncated: bool(f.truncated),
    route: oneOf(f.route, ROUTES),
    latencyMs: integer(f.latencyMs, 0, 3_600_000),
    citations: f.citations.map(citation),
  };
  const ordinals = new Set(result.citations.map(c => String(c.ordinal)));
  const markers = new Set([...result.answer.matchAll(/\[([0-9]+)\]/g)].map(m => m[1]!));
  requireValue(ordinals.size === result.citations.length && markers.size === ordinals.size &&
    [...markers].every(n => ordinals.has(n)));

  if (result.refused) {
    requireValue(result.grounded !== true && result.refusalReason !== null &&
      !result.truncated && ordinals.size === 0 &&
      (result.grounded === false) === (result.refusalReason === "ungrounded"));
  } else if (result.route === "chitchat") {
    requireValue(result.grounded === null && result.answer === CHITCHAT &&
      result.refusalReason === null && !result.truncated && ordinals.size === 0 &&
      result.regenerations === 0);
  } else {
    requireValue(result.route === "in_scope" && result.grounded === true &&
      result.refusalReason === null && ordinals.size > 0);
  }

  return result;
}

/** Protocol state across frames. The caller holds the terminal until EOF. */
export class InternalEventValidator {
  private readonly expectedRunId: string;
  private sequence = 0;
  private openStep: NodeName | null = null;
  private finalized = false;
  private terminal = false;
  private classifications = 0;
  private generations = 0;
  private verifications = 0;

  constructor(expectedRunId: string) {
    this.expectedRunId = uuid(expectedRunId);
  }

  accept(frame: SseFrame): InternalEvent | null {
    requireValue(!this.terminal);
    if (frame.kind === "heartbeat") {
      requireValue(this.sequence > 0);
      return null;
    }
    requireValue(frame.id === this.sequence + 1 && frame.id <= MAX_EVENTS);
    const value = uniqueJson(frame.data);

    if (frame.name === "run.started") {
      requireValue(this.sequence === 0);
      const d = object(value, ["runId", "cache"]);
      requireValue(uuid(d.runId) === this.expectedRunId && d.cache === "none");
      this.sequence++;
      return { name: "run.started", data: { runId: this.expectedRunId, cache: "none" } };
    }

    requireValue(this.sequence > 0);
    let event: InternalEvent;
    switch (frame.name) {
      case "step.started": {
        requireValue(!this.finalized && this.openStep === null);
        const d = object(value, ["node"]);
        const node = oneOf(d.node, NODES);
        this.openStep = node;
        event = { name: "step.started", data: { node } };
        break;
      }
      case "step.completed": {
        requireValue(!this.finalized && this.openStep !== null);
        const d = object(value, ["node", "durationMs", "summary"]);
        const node = oneOf(d.node, NODES);
        requireValue(node === this.openStep);
        object(d.summary, []);
        const durationMs = integer(d.durationMs, 0, 3_600_000);
        this.openStep = null;
        this.finalized = node === "finalize";
        if (node === "classify") this.classifications++;
        if (node === "generate") this.generations++;
        if (node === "verify") this.verifications++;
        event = { name: "step.completed", data: { node, durationMs, summary: {} } };
        break;
      }
      case "final": {
        requireValue(this.openStep === null && this.finalized);
        const data = validateInternalFinal(value);
        requireValue(data.runId === this.expectedRunId);
        if (!data.refused) requireValue(this.classifications === 1);
        if (!data.refused && data.route === "in_scope") {
          requireValue(this.generations === data.regenerations + 1 &&
            this.verifications === this.generations);
        } else if (!data.refused && data.route === "chitchat") {
          requireValue(this.generations === 0 && this.verifications === 0);
        }
        event = { name: "final", data };
        this.terminal = true;
        break;
      }
      case "error": {
        const d = object(value, ["code", "message"]);
        const code = oneOf(d.code, ERRORS);
        text(d.message, 200);
        // Do not propagate upstream text even when it meets the string schema.
        event = { name: "error", data: { code, message: "The answer could not be completed." } };
        this.terminal = true;
        break;
      }
      default:
        // A token event would be a regression to unverified publication.
        throw new InternalProtocolError();
    }
    this.sequence++;
    return event;
  }

  get hasTerminal(): boolean { return this.terminal; }

  finish(): void { requireValue(this.terminal); }
}
