/** Tenant-scoped, short transactions. No provider or network calls in this file. */
import { randomUUID } from "node:crypto";
import { sql, type SQL } from "drizzle-orm";
import type { Tx } from "../../db/client";
import { withTenant } from "../../db/withTenant";
import { AppError, ConflictError, ForbiddenError, NotFoundError } from "../../lib/errors";
import { iso } from "../../lib/http";
import { queryRunIdFor, validateInternalFinal, type InternalFinal } from "../../integrations/internalEvents";
import type { AiQueryRequest } from "../../integrations/internalQuery";
import type { SendMessage } from "./chat.schemas";
import { normalizedEvidence, sanitizeHistory } from "./chat.text";

export interface ChatActor { workspaceId: string; userId: string }
export interface TurnIdentity { conversationId: string; userMessageId: string; requestId: string }
type Status = "pending" | "streaming" | "complete" | "refused" | "failed";
type ConversationRow = { id: string; title: string; created_at: Date | string; updated_at: Date | string };
type Metadata = Pick<InternalFinal, "runId" | "grounded" | "refusalReason" | "regenerations" | "route" | "truncated" | "latencyMs"> & {
  costUsd: number; priceKnown: boolean;
};
export interface CitationView {
  ordinal: number; chunkId: string | null; documentId: string | null;
  filename: string; page: number | null; snippet: string; score: number | null;
}
interface TurnRow {
  user_message_id: string; assistant_message_id: string; conversation_id: string;
  request_id: string; index_config_id: string; top_k: number;
  question: string; answer: string; status: Status;
  created_at: string | Date; error_code: string | null; final_metadata: Metadata | null;
}
export interface TurnView {
  userMessageId: string; messageId: string; conversationId: string;
  question: string; answer: string; status: Status; createdAt: string;
  errorCode: string | null; final: Metadata | null; citations: CitationView[];
}
export type Admission =
  | { kind: "replay"; turn: TurnView }
  | { kind: "started"; identity: TurnIdentity; messageId: string; request: AiQueryRequest; runId: string };

const active = (status: Status) => status === "pending" || status === "streaming";
const stale = () => new ConflictError("turn_not_active", "This answer attempt is no longer active.");
const integrity = () => new AppError(502, "citation_integrity", "Bad Gateway", "The answer could not be matched to its recorded evidence.");
const runIntegrity = () => new AppError(502, "run_integrity", "Bad Gateway", "The answer could not be matched to its recorded run.");
const missing = () => new NotFoundError();
const rows = async <T>(tx: Tx, statement: SQL): Promise<T[]> => (await tx.execute(statement)).rows as unknown as T[];
const first = async <T>(tx: Tx, statement: SQL): Promise<T | undefined> => (await rows<T>(tx, statement))[0];

function conversation(row: ConversationRow) {
  return { id: row.id, title: row.title, createdAt: iso(row.created_at), updatedAt: iso(row.updated_at) };
}

/** Membership is rechecked inside the transaction, including after a long AI run.
 * Mutations hold share locks against role revocation / soft deletion until commit.
 */
async function authorize(tx: Tx, actor: ChatActor, write: boolean) {
  const member = await first<{ role: string }>(tx, sql`
    SELECT m.role FROM workspace_members m
    JOIN workspaces w ON w.id = m.workspace_id
    JOIN users u ON u.id = m.user_id
    WHERE m.workspace_id = ${actor.workspaceId} AND m.user_id = ${actor.userId}
      AND w.deleted_at IS NULL AND u.disabled_at IS NULL
    FOR SHARE OF m, w, u
  `);
  if (!member) throw missing();
  if (write && !["owner", "admin", "member"].includes(member.role)) throw new ForbiddenError();
}

// Conversation row is the cross-process mutex for every transition in a turn.
// The lock order is membership (if needed), conversation, then messages/turn/run.
async function ownConversation(tx: Tx, actor: ChatActor, cid: string, lock = false) {
  const row = await first<ConversationRow>(tx, sql`
    SELECT id, title, created_at, updated_at FROM conversations
    WHERE workspace_id = ${actor.workspaceId} AND id = ${cid} AND created_by = ${actor.userId}
    ${lock ? sql`FOR UPDATE` : sql`FOR SHARE`}
  `);
  if (!row) throw missing();
  return row;
}

export function createConversation(actor: ChatActor, title = "New conversation") {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, true);
    return conversation((await first<ConversationRow>(tx, sql`
      INSERT INTO conversations (workspace_id, created_by, title)
      VALUES (${actor.workspaceId}, ${actor.userId}, ${title})
      RETURNING id, title, created_at, updated_at
    `))!);
  });
}
export function listConversations(actor: ChatActor, limit = 50) {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, false);
    return (await rows<ConversationRow>(tx, sql`
      SELECT id, title, created_at, updated_at FROM conversations
      WHERE workspace_id = ${actor.workspaceId} AND created_by = ${actor.userId}
      ORDER BY updated_at DESC, id LIMIT ${limit}
    `)).map(conversation);
  });
}
export function getConversation(actor: ChatActor, cid: string) {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, false);
    return conversation(await ownConversation(tx, actor, cid));
  });
}

const TURN_SELECT = sql`
  SELECT t.user_message_id, t.assistant_message_id, t.conversation_id, t.request_id,
         t.index_config_id, t.top_k, t.created_at, t.error_code, t.final_metadata,
         u.content AS question, a.content AS answer, a.status
  FROM chat_turns t
  JOIN messages u ON u.id = t.user_message_id AND u.workspace_id = t.workspace_id
    AND u.conversation_id = t.conversation_id AND u.role = 'user'
  JOIN messages a ON a.id = t.assistant_message_id AND a.workspace_id = t.workspace_id
    AND a.conversation_id = t.conversation_id AND a.role = 'assistant'
`;
function findTurn(tx: Tx, actor: ChatActor, cid: string, mid: string) {
  return first<TurnRow>(tx, sql`
    ${TURN_SELECT}
    WHERE t.workspace_id = ${actor.workspaceId} AND t.conversation_id = ${cid}
      AND t.user_message_id = ${mid}
  `);
}
async function findAttempt(tx: Tx, actor: ChatActor, identity: TurnIdentity) {
  const turn = await findTurn(tx, actor, identity.conversationId, identity.userMessageId);
  if (!turn || turn.request_id !== identity.requestId) throw stale();
  return turn;
}
async function views(tx: Tx, actor: ChatActor, turns: TurnRow[]): Promise<TurnView[]> {
  if (!turns.length) return [];
  const citations = await rows<CitationView & { messageId: string }>(tx, sql`
    SELECT message_id AS "messageId", ordinal, chunk_id AS "chunkId", document_id AS "documentId",
      filename, page_start AS page, snippet, score
    FROM message_citations WHERE workspace_id = ${actor.workspaceId}
      AND message_id IN (${sql.join(turns.map(t => sql`${t.assistant_message_id}`), sql`, `)})
    ORDER BY message_id, ordinal
  `);
  const grouped = new Map<string, CitationView[]>();
  for (const { messageId, ...citation } of citations) {
    const group = grouped.get(messageId) ?? [];
    group.push(citation);
    grouped.set(messageId, group);
  }
  return turns.map(t => ({
    userMessageId: t.user_message_id, messageId: t.assistant_message_id, conversationId: t.conversation_id,
    question: t.question, answer: t.answer, status: t.status, createdAt: iso(t.created_at),
    errorCode: t.error_code, final: t.final_metadata, citations: grouped.get(t.assistant_message_id) ?? [],
  }));
}
export function listTurns(actor: ChatActor, cid: string, limit = 50) {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, false);
    await ownConversation(tx, actor, cid);
    const turns = await rows<TurnRow>(tx, sql`
      ${TURN_SELECT} WHERE t.workspace_id = ${actor.workspaceId} AND t.conversation_id = ${cid}
      ORDER BY t.created_at DESC, t.user_message_id DESC LIMIT ${limit}
    `);
    return views(tx, actor, turns.reverse());
  });
}
export function getTurn(actor: ChatActor, cid: string, userMessageId: string) {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, false);
    await ownConversation(tx, actor, cid);
    const turn = await findTurn(tx, actor, cid, userMessageId);
    if (!turn) throw missing();
    return (await views(tx, actor, [turn]))[0]!;
  });
}

async function budget(tx: Tx, actor: ChatActor) {
  // UTC day, numeric arithmetic. Count recorded spend; no claim that unknown
  // model prices or concurrent in-flight calls are reserved by this gate.
  const allowed = await first<{ allowed: boolean }>(tx, sql`
    SELECT CASE WHEN NOT (w.settings ? 'daily_budget_usd') THEN true
      WHEN jsonb_typeof(w.settings->'daily_budget_usd') = 'number' THEN
        (w.settings->>'daily_budget_usd')::numeric >
        COALESCE((SELECT sum(r.cost_usd) FROM query_runs r
          WHERE r.workspace_id = w.id AND r.source = 'chat'
            AND r.created_at >= date_trunc('day', clock_timestamp(), 'UTC')), 0)
      ELSE false END AS allowed
    FROM workspaces w WHERE w.id = ${actor.workspaceId}
  `);
  if (!allowed?.allowed) throw new AppError(429, "daily_budget_exceeded", "Too Many Requests", "The workspace's daily answer budget has been reached.");
}

async function touchConversation(tx: Tx, actor: ChatActor, cid: string) {
  await tx.execute(sql`UPDATE conversations SET updated_at = clock_timestamp()
    WHERE workspace_id = ${actor.workspaceId} AND id = ${cid} AND created_by = ${actor.userId}`);
}
async function markFailed(tx: Tx, actor: ChatActor, turn: TurnRow, code: string) {
  await tx.execute(sql`UPDATE messages SET status = 'failed', content = ''
    WHERE workspace_id = ${actor.workspaceId} AND id = ${turn.assistant_message_id}
      AND status IN ('pending','streaming')`);
  await tx.execute(sql`UPDATE chat_turns SET error_code = ${code}, heartbeat_at = clock_timestamp()
    WHERE workspace_id = ${actor.workspaceId} AND user_message_id = ${turn.user_message_id}`);
  await touchConversation(tx, actor, turn.conversation_id);
}

// Reap on admission. A stale stream's eventual final/error cannot overwrite
// the terminal message, and a fresh user message can proceed.
async function reapStale(tx: Tx, actor: ChatActor, cid: string, leaseMs: number) {
  const expired = await rows<TurnRow>(tx, sql`
    ${TURN_SELECT} WHERE t.workspace_id = ${actor.workspaceId} AND t.conversation_id = ${cid}
      AND a.status IN ('pending','streaming')
      AND t.heartbeat_at < clock_timestamp() - (${leaseMs}::integer * interval '1 millisecond')
  `);
  for (const turn of expired) await markFailed(tx, actor, turn, "stale_turn");
}

export function prepareTurn(actor: ChatActor, cid: string, input: SendMessage, leaseMs = 120_000): Promise<Admission> {
  if (!Number.isInteger(leaseMs) || leaseMs < 30_000 || leaseMs > 3_600_000) throw new Error("Invalid chat lease");
  return withTenant<Admission>(actor.workspaceId, async tx => {
    await authorize(tx, actor, true);
    await ownConversation(tx, actor, cid, true);
    await reapStale(tx, actor, cid, leaseMs);
    const previous = await findTurn(tx, actor, cid, input.id);
    if (previous) {
      if (previous.question !== input.content || previous.top_k !== input.topK)
        throw new AppError(422, "message_id_conflict", "Request validation failed", "This message ID has already been used with different input.");
      if (active(previous.status)) throw new ConflictError("message_in_progress", "This message is already being answered.");
      return { kind: "replay", turn: (await views(tx, actor, [previous]))[0]! };
    }
    const busy = await first(tx, sql`
      ${TURN_SELECT} WHERE t.workspace_id = ${actor.workspaceId} AND t.conversation_id = ${cid}
        AND a.status IN ('pending','streaming') LIMIT 1
    `);
    if (busy) throw new ConflictError("conversation_busy", "Wait for the current answer to finish.");
    await budget(tx, actor);
    const recipe = await first<{ id: string }>(tx, sql`SELECT id FROM index_configs
      WHERE workspace_id = ${actor.workspaceId} AND is_default FOR SHARE`);
    if (!recipe) throw new ConflictError("index_config_not_found", "The workspace has no default index recipe.");

    const prior = await rows<TurnRow>(tx, sql`
      ${TURN_SELECT} WHERE t.workspace_id = ${actor.workspaceId} AND t.conversation_id = ${cid}
        AND a.status IN ('complete','refused') AND t.final_metadata IS NOT NULL
      ORDER BY t.created_at DESC, t.user_message_id DESC LIMIT 3
    `);
    const history: AiQueryRequest["conversation"] = [];
    for (const turn of prior.reverse()) {
      const question = sanitizeHistory(turn.question), answer = sanitizeHistory(turn.answer);
      if (question && answer) history.push({ role: "user", content: question }, { role: "assistant", content: answer });
    }
    const user = await first(tx, sql`
      INSERT INTO messages (id, workspace_id, conversation_id, role, content, status)
      VALUES (${input.id}, ${actor.workspaceId}, ${cid}, 'user', ${input.content}, 'complete')
      ON CONFLICT (id) DO NOTHING RETURNING id
    `);
    // A global UUID collision across tenants or conversations never reveals an existing row.
    if (!user) throw new ConflictError("message_id_unavailable", "Use a new message ID.");
    const assistant = randomUUID(), requestId = randomUUID();
    await tx.execute(sql`
      INSERT INTO messages (id, workspace_id, conversation_id, role, status)
      VALUES (${assistant}, ${actor.workspaceId}, ${cid}, 'assistant', 'pending')
    `);
    await tx.execute(sql`
      INSERT INTO chat_turns (workspace_id, conversation_id, user_message_id, assistant_message_id, request_id, index_config_id, top_k)
      VALUES (${actor.workspaceId}, ${cid}, ${input.id}, ${assistant}, ${requestId}, ${recipe.id}, ${input.topK})
    `);
    await touchConversation(tx, actor, cid);
    return {
      kind: "started", identity: { conversationId: cid, userMessageId: input.id, requestId },
      messageId: assistant, runId: queryRunIdFor(actor.workspaceId, requestId),
      request: { question: input.content, conversation: history, index_config_id: recipe.id, pipeline_config: { top_k: input.topK } },
    };
  });
}

function matchingRun(actor: ChatActor, turn: TurnRow) {
  return sql`id = ${queryRunIdFor(actor.workspaceId, turn.request_id)}
    AND workspace_id = ${actor.workspaceId} AND source = 'chat' AND cache_hit = 'none'
    AND index_config_id = ${turn.index_config_id} AND question = ${turn.question}
    AND pipeline_config->>'request_id' = ${turn.request_id}
    AND pipeline_config->'top_k' = to_jsonb(${turn.top_k}::integer)
    AND jsonb_typeof(pipeline_config->'verify') = 'object'
    AND (conversation_id IS NULL OR conversation_id = ${turn.conversation_id})
    AND (message_id IS NULL OR message_id = ${turn.assistant_message_id})`;
}

/** Only call after the validated run.started event. Link the actual run without
 * waiting for its generation to finish (it may already be terminal).
 */
export function markStreaming(actor: ChatActor, identity: TurnIdentity, runId: string) {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, true);
    await ownConversation(tx, actor, identity.conversationId, true);
    const turn = await findAttempt(tx, actor, identity);
    if (turn.status !== "pending") throw stale();
    if (runId !== queryRunIdFor(actor.workspaceId, identity.requestId)) throw runIntegrity();
    const linked = await first(tx, sql`
      UPDATE query_runs SET conversation_id = ${turn.conversation_id}, message_id = ${turn.assistant_message_id}
      WHERE ${matchingRun(actor, turn)} RETURNING id
    `);
    if (!linked) throw runIntegrity();
    await tx.execute(sql`UPDATE messages SET status = 'streaming'
      WHERE workspace_id = ${actor.workspaceId} AND id = ${turn.assistant_message_id} AND status = 'pending'`);
    await tx.execute(sql`UPDATE chat_turns SET heartbeat_at = clock_timestamp()
      WHERE workspace_id = ${actor.workspaceId} AND user_message_id = ${turn.user_message_id}`);
  });
}

export function heartbeatTurn(actor: ChatActor, identity: TurnIdentity) {
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, true);
    await ownConversation(tx, actor, identity.conversationId, true);
    const turn = await findAttempt(tx, actor, identity);
    if (!active(turn.status)) return false;
    await tx.execute(sql`UPDATE chat_turns SET heartbeat_at = clock_timestamp()
      WHERE workspace_id = ${actor.workspaceId} AND user_message_id = ${turn.user_message_id}`);
    return true;
  });
}

// Cleanup can still close an already-authorized turn after membership is revoked.
// No content is returned and the exact conversation owner/attempt must match.
const FAILURE_CODES = new Set([
  "cancelled", "server_shutdown", "deadline_exceeded", "upstream_stalled",
  "upstream_unavailable", "upstream_truncated", "upstream_protocol_error", "upstream_error",
  "llm_timeout", "llm_unavailable", "llm_bad_response", "llm_blocked", "llm_config",
  "evidence_integrity", "agent_budget_exhausted", "run_persistence_failed",
  "citation_integrity", "run_integrity", "persistence_failed", "internal_error",
  "membership_revoked", "verification_incomplete", "retrieval_failed",
]);
export function failTurn(actor: ChatActor, identity: TurnIdentity, code: string) {
  const safeCode = FAILURE_CODES.has(code) ? code : "internal_error";
  return withTenant(actor.workspaceId, async tx => {
    await ownConversation(tx, actor, identity.conversationId, true);
    const turn = await findAttempt(tx, actor, identity);
    if (!active(turn.status)) return false;
    await markFailed(tx, actor, turn, safeCode);
    return true;
  });
}

/** The final frame is not sufficient. Commit only after matching a durable
 * verified Python run and rechecking every citation against current tenant data.
 */
export async function finishTurn(actor: ChatActor, identity: TurnIdentity, value: InternalFinal) {
  const final = validateInternalFinal(value);
  return withTenant(actor.workspaceId, async tx => {
    await authorize(tx, actor, true);
    await ownConversation(tx, actor, identity.conversationId, true);
    const turn = await findAttempt(tx, actor, identity);
    if (turn.status !== "streaming") throw stale();
    if (final.runId !== queryRunIdFor(actor.workspaceId, identity.requestId)) throw runIntegrity();
    if (final.citations.some(c => c.ordinal > turn.top_k)) throw integrity();
    const run = await first<{ cost_usd: string; latency_ms: number; price_known: boolean }>(tx, sql`
      SELECT cost_usd, latency_ms,
        NOT EXISTS (SELECT 1 FROM llm_calls l WHERE l.workspace_id = query_runs.workspace_id
          AND l.run_id = query_runs.id AND NOT l.price_known) AS price_known
      FROM query_runs WHERE ${matchingRun(actor, turn)}
        AND conversation_id = ${turn.conversation_id} AND message_id = ${turn.assistant_message_id}
        AND status = 'succeeded' AND finished_at IS NOT NULL AND error IS NULL
        AND answer = ${final.answer} AND refused = ${final.refused}
        AND grounded IS NOT DISTINCT FROM ${final.grounded}::boolean
        AND regenerations = ${final.regenerations}
        AND pipeline_config->'agent'->>'route' = ${final.route ?? "none"}
        AND pipeline_config->>'grounded_status' = ${final.grounded === true ? "verified" : final.grounded === false ? "unsupported" : "not_verified"}
        AND abs(latency_ms - ${final.latencyMs}::integer) <= 1
      FOR UPDATE
    `);
    if (!run) throw runIntegrity();

    // Each check and insert participates in this same transaction.
    // Lock sources in stable order to limit contention with reindexing/deletion.
    const cited = [...final.citations].sort((a, b) => a.chunkId.localeCompare(b.chunkId));
    const ids = new Set<string>();
    for (const citation of cited) {
      if (ids.has(citation.chunkId) || !Number.isFinite(Math.fround(citation.score))) throw integrity();
      ids.add(citation.chunkId);
      const source = await first<{ filename: string; content: string; page_start: number | null; page_end: number | null }>(tx, sql`
        SELECT d.filename, c.content, c.page_start, c.page_end
        FROM chunks c JOIN documents d ON d.id = c.document_id AND d.workspace_id = c.workspace_id
        JOIN document_index_status s ON s.document_id = d.id AND s.workspace_id = c.workspace_id
          AND s.index_config_id = c.index_config_id
        WHERE c.workspace_id = ${actor.workspaceId} AND c.id = ${citation.chunkId}
          AND d.id = ${citation.documentId} AND c.index_config_id = ${turn.index_config_id}
          AND d.deleted_at IS NULL AND s.status = 'ready'
        FOR SHARE OF c, d, s
      `);
      if (!source || source.filename !== citation.filename || source.page_start !== citation.pageStart ||
          source.page_end !== citation.pageEnd || !citation.snippet ||
          !normalizedEvidence(source.content).startsWith(citation.snippet)) throw integrity();
      await tx.execute(sql`
        INSERT INTO message_citations (message_id, workspace_id, ordinal, chunk_id, document_id, filename, page_start, snippet, score)
        VALUES (${turn.assistant_message_id}, ${actor.workspaceId}, ${citation.ordinal}, ${citation.chunkId},
          ${citation.documentId}, ${source.filename}, ${source.page_start}, ${citation.snippet}, ${citation.score})
      `);
    }
    const metadata: Metadata = {
      runId: final.runId, refusalReason: final.refusalReason, grounded: final.grounded,
      regenerations: final.regenerations, route: final.route, truncated: final.truncated,
      latencyMs: run.latency_ms, costUsd: Number(run.cost_usd), priceKnown: run.price_known,
    };
    await tx.execute(sql`UPDATE messages SET status = ${final.refused ? "refused" : "complete"}, content = ${final.answer}
      WHERE workspace_id = ${actor.workspaceId} AND id = ${turn.assistant_message_id} AND status = 'streaming'`);
    await tx.execute(sql`UPDATE chat_turns SET final_metadata = ${JSON.stringify(metadata)}::jsonb, heartbeat_at = clock_timestamp()
      WHERE workspace_id = ${actor.workspaceId} AND user_message_id = ${turn.user_message_id}`);
    await touchConversation(tx, actor, turn.conversation_id);
    const result = await findAttempt(tx, actor, identity);
    return (await views(tx, actor, [result]))[0]!;
  });
}
