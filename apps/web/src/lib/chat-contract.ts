/** Browser-facing wire contract, not an import of server/database code.
 * Validate at the transport boundary before putting any data in UI state.
 */
export class ProtocolError extends Error {
  constructor() { super("The server returned an invalid chat response."); this.name = "ProtocolError"; }
}
export function check(value: unknown): asserts value {
  if (!value) throw new ProtocolError();
}
export function record(value: unknown, keys?: readonly string[]): Record<string, unknown> {
  check(typeof value === "object" && value !== null && !Array.isArray(value));
  const result = value as Record<string, unknown>;
  if (keys) check(Object.keys(result).length === keys.length && keys.every(k => Object.hasOwn(result, k)));
  return result;
}
export function string(value: unknown, max: number, nonempty = false): string {
  check(typeof value === "string" && value.length <= max && (!nonempty || value.trim().length > 0));
  check(!/[\u0000\ud800-\udfff]/u.test(value));
  return value;
}
export function uuid(value: unknown): string {
  check(typeof value === "string" && /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(value));
  check(value !== "00000000-0000-0000-0000-000000000000");
  return value;
}
export function integer(value: unknown, min: number, max: number): number {
  check(typeof value === "number" && Number.isInteger(value) && value >= min && value <= max);
  return value;
}
export function finite(value: unknown): number { check(typeof value === "number" && Number.isFinite(value)); return value; }
export function bool(value: unknown): boolean { check(typeof value === "boolean"); return value; }
export function one<const T>(value: unknown, values: readonly T[]): T { check(values.includes(value as T)); return value as T; }
export function nullable<T>(value: unknown, parse: (value: unknown) => T): T | null {
  return value === null ? null : parse(value);
}
export function array<T>(value: unknown, max: number, parse: (value: unknown) => T): T[] {
  check(Array.isArray(value) && value.length <= max);
  return value.map(parse);
}
export function code(value: unknown): string {
  check(typeof value === "string" && /^[a-z][a-z0-9_]{0,63}$/.test(value));
  return value;
}
export function timestamp(value: unknown): string {
  const result = string(value, 64, true);
  check(Number.isFinite(Date.parse(result)));
  return result;
}
export const CHITCHAT = "Hello! I answer questions using the documents in your workspace. Ask me something about them.";
export const NODES = ["classify", "rewrite", "retrieve", "grade", "evidence", "generate", "verify", "finalize"] as const;
export type NodeName = typeof NODES[number];
export interface User { id: string; email: string; displayName: string }
export interface Session { accessToken: string; user: User }
export function parseSession(value: unknown): Session {
  const v = record(value, ["accessToken", "tokenType", "expiresIn", "user"]);
  const u = record(v.user, ["id", "email", "displayName"]);
  check(v.tokenType === "Bearer");
  integer(v.expiresIn, 1, 86_400);
  // Do not let a malformed response inject an Authorization header.
  const accessToken = string(v.accessToken, 8192, true);
  check(/^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/.test(accessToken));
  return { accessToken, user: Object.freeze({ id: uuid(u.id), email: string(u.email, 254, true), displayName: string(u.displayName, 160, true) }) };
}
export interface Workspace { id: string; name: string; slug: string; role: "viewer" | "member" | "admin" | "owner" }
export function parseWorkspace(value: unknown): Workspace {
  const v = record(value);
  const slug = string(v.slug, 40, true);
  check(/^[a-z0-9][a-z0-9-]*[a-z0-9]$/.test(slug));
  return { id: uuid(v.id), name: string(v.name, 160, true), slug, role: one(v.role, ["viewer", "member", "admin", "owner"]) };
}
export interface Conversation { id: string; title: string; createdAt: string; updatedAt: string }
export function parseConversation(value: unknown): Conversation {
  const v = record(value, ["id", "title", "createdAt", "updatedAt"]);
  return { id: uuid(v.id), title: string(v.title, 240, true), createdAt: timestamp(v.createdAt), updatedAt: timestamp(v.updatedAt) };
}
export interface Citation { ordinal: number; chunkId: string | null; documentId: string | null; filename: string; page: number | null; snippet: string; score: number | null }
export function parseCitations(value: unknown): Citation[] {
  const citations = array(value, 20, val => {
    const v = record(val, ["ordinal", "chunkId", "documentId", "filename", "page", "snippet", "score"]);
    return { ordinal: integer(v.ordinal, 1, 20), chunkId: nullable(v.chunkId, uuid),
      documentId: nullable(v.documentId, uuid), filename: string(v.filename, 510, true),
      page: nullable(v.page, x => integer(x, 0, 100_000)), snippet: string(v.snippet, 480),
      score: nullable(v.score, finite) };
  });
  check(new Set(citations.map(c => c.ordinal)).size === citations.length);
  return citations;
}
const META_KEYS = ["runId", "grounded", "refusalReason", "regenerations", "route", "truncated", "latencyMs", "costUsd", "priceKnown"] as const;
export interface FinalMetadata {
  runId: string; grounded: boolean | null; refusalReason: string | null; regenerations: number;
  route: "in_scope" | "unsafe" | "chitchat" | null; truncated: boolean;
  latencyMs: number; costUsd: number; priceKnown: boolean;
}
export function parseMetadata(value: unknown): FinalMetadata {
  const v = record(value, META_KEYS);
  const costUsd = finite(v.costUsd);
  check(costUsd >= 0);
  return { runId: uuid(v.runId), grounded: nullable(v.grounded, bool), refusalReason: nullable(v.refusalReason, code),
    regenerations: integer(v.regenerations, 0, 2), route: one(v.route, ["in_scope", "unsafe", "chitchat", null]),
    truncated: bool(v.truncated), latencyMs: integer(v.latencyMs, 0, 3_600_000), costUsd, priceKnown: bool(v.priceKnown) };
}
export type TurnStatus = "pending" | "streaming" | "complete" | "refused" | "failed";
export interface Turn {
  userMessageId: string; messageId: string; conversationId: string; question: string; answer: string;
  status: TurnStatus; createdAt: string; errorCode: string | null; final: FinalMetadata | null; citations: Citation[];
}
export function verifyAnswer(status: "complete" | "refused", answer: string, cites: readonly Citation[], final: FinalMetadata): void {
  check(answer.trim().length > 0);
  const markers = new Set([...answer.matchAll(/\[([0-9]+)\]/g)].map(m => m[1]!));
  const ordinals = new Set(cites.map(c => String(c.ordinal)));
  check(markers.size === ordinals.size && [...markers].every(m => ordinals.has(m)));
  if (status === "refused") {
    check(final.grounded !== true && final.refusalReason !== null && !final.truncated && cites.length === 0 &&
      (final.grounded === false) === (final.refusalReason === "ungrounded"));
  } else if (final.route === "chitchat") {
    check(final.grounded === null && final.refusalReason === null && !final.truncated && final.regenerations === 0 &&
      answer === CHITCHAT && cites.length === 0);
  } else {
    check(final.grounded === true && final.route === "in_scope" && final.refusalReason === null && cites.length > 0);
  }
}
export function parseTurn(value: unknown): Turn {
  const v = record(value, ["userMessageId", "messageId", "conversationId", "question", "answer", "status", "createdAt", "errorCode", "final", "citations"]);
  const t: Turn = {
    userMessageId: uuid(v.userMessageId), messageId: uuid(v.messageId), conversationId: uuid(v.conversationId),
    question: string(v.question, 16_000, true), answer: string(v.answer, 200_000),
    status: one(v.status, ["pending", "streaming", "complete", "refused", "failed"]),
    createdAt: timestamp(v.createdAt), errorCode: nullable(v.errorCode, code), final: nullable(v.final, parseMetadata),
    citations: parseCitations(v.citations),
  };
  check(t.userMessageId !== t.messageId);
  if (t.status === "complete" || t.status === "refused") {
    check(t.final !== null && t.errorCode === null);
    verifyAnswer(t.status, t.answer, t.citations, t.final);
  } else {
    check(t.final === null && t.answer === "" && t.citations.length === 0);
    check((t.status === "failed") === (t.errorCode !== null));
  }
  return t;
}

export interface Step { node: NodeName; durationMs: number | null }
export interface Completion extends FinalMetadata { messageId: string; userMessageId: string; status: "complete" | "refused"; replayed: boolean }
export interface StreamProblem { messageId: string; userMessageId: string; code: string; detail: string; status: number; recorded: boolean }
export type ChatEvent =
  | { name: "message.accepted"; data: { messageId: string; userMessageId: string; replayed: boolean } }
  | { name: "run.started"; data: { runId: string; cache: "none" } }
  | { name: "step.started"; data: { node: NodeName } }
  | { name: "step.completed"; data: { node: NodeName; durationMs: number } }
  | { name: "token"; data: { text: string } }
  | { name: "citations"; data: Citation[] }
  | { name: "message.completed"; data: Completion }
  | { name: "error"; data: StreamProblem };
function uniqueJson(raw: string): unknown {
  try {
    const value: unknown = JSON.parse(raw);
    const levels: (Set<string> | null)[] = [];
    for (let i = 0; i < raw.length; i++) {
      const symbol = raw[i];
      if (symbol === "{" || symbol === "[") {
        levels.push(symbol === "{" ? new Set() : null);
        check(levels.length <= 16);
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
          check(keys instanceof Set);
          const key: string = JSON.parse(raw.slice(start, i + 1));
          check(!keys.has(key));
          keys.add(key);
        }
      }
    }
    return value;
  } catch {
    throw new ProtocolError();
  }
}

export function parseChatEvent(name: string, raw: string): ChatEvent {
  const value = uniqueJson(raw);
  switch (name) {
    case "message.accepted": {
      const v = record(value, ["messageId", "userMessageId", "replayed"]);
      return { name, data: { messageId: uuid(v.messageId), userMessageId: uuid(v.userMessageId), replayed: bool(v.replayed) } };
    }
    case "run.started": {
      const v = record(value, ["runId", "cache"]);
      check(v.cache === "none");
      return { name, data: { runId: uuid(v.runId), cache: "none" } };
    }
    case "step.started": {
      const v = record(value, ["node"]);
      return { name, data: { node: one(v.node, NODES) } };
    }
    case "step.completed": {
      const v = record(value, ["node", "durationMs", "summary"]);
      record(v.summary, []);
      return { name, data: { node: one(v.node, NODES), durationMs: integer(v.durationMs, 0, 3_600_000) } };
    }
    case "token": {
      const v = record(value, ["text"]);
      return { name, data: { text: string(v.text, 200_000, true) } };
    }
    case "citations": return { name, data: parseCitations(value) };
    case "message.completed": {
      const v = record(value, [...META_KEYS, "messageId", "userMessageId", "status", "replayed"]);
      return { name, data: { ...parseMetadata(Object.fromEntries(META_KEYS.map(k => [k, v[k]]))),
        messageId: uuid(v.messageId), userMessageId: uuid(v.userMessageId),
        status: one(v.status, ["complete", "refused"]), replayed: bool(v.replayed) } };
    }
    case "error": {
      const v = record(value, ["type", "status", "title", "detail", "code", "messageId", "userMessageId", "recorded"]);
      const c = code(v.code);
      check(v.type === "urn:assay:problem:" + c);
      string(v.title, 256, true);
      return { name, data: { code: c, status: integer(v.status, 400, 599), detail: string(v.detail, 512, true),
        messageId: uuid(v.messageId), userMessageId: uuid(v.userMessageId), recorded: bool(v.recorded) } };
    }
    default: throw new ProtocolError();
  }
}

/** React renders these as plain text + buttons, never as injected HTML. */
export type AnswerPart = { kind: "text"; text: string } | { kind: "citation"; ordinal: number };
export function answerParts(answer: string, citations: readonly Citation[]): AnswerPart[] {
  const available = new Set(citations.map(c => String(c.ordinal)));
  const parts: AnswerPart[] = [];
  let cursor = 0;
  for (const match of answer.matchAll(/\[([0-9]+)\]/g)) {
    if (!available.has(match[1]!)) continue;
    if (match.index > cursor) parts.push({ kind: "text", text: answer.slice(cursor, match.index) });
    parts.push({ kind: "citation", ordinal: Number(match[1]) });
    cursor = match.index + match[0].length;
  }
  if (cursor < answer.length) parts.push({ kind: "text", text: answer.slice(cursor) });
  return parts;
}
