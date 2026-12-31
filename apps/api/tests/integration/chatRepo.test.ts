import { createHash, randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { closeDb, db } from "../../src/db/client";
import { withTenant } from "../../src/db/withTenant";
import { chatTurns } from "../../src/db/schema";
import { InternalProtocolError, type InternalFinal, type InternalCitation } from "../../src/integrations/internalEvents";
import { sendMessageBody } from "../../src/modules/chat/chat.schemas";
import * as chat from "../../src/modules/chat/chat.repo";
import { ChatService, type ChatPersistence } from "../../src/modules/chat/chat.service";
import type { ChatSink, PublicEventName } from "../../src/modules/chat/chat.channel";
import { AiUpstreamError, type AiClient } from "../../src/integrations/aiClient";
import { setTimeout as delay } from "node:timers/promises";

const owner = randomUUID(), member = randomUUID(), viewer = randomUUID(), outsider = randomUUID();
const wsA = randomUUID(), wsB = randomUUID(), cfgA = randomUUID(), cfgB = randomUUID();
const a = { workspaceId: wsA, userId: owner };
const b = { workspaceId: wsB, userId: owner };
const m = { workspaceId: wsA, userId: member };
const v = { workspaceId: wsA, userId: viewer };
const o = { workspaceId: wsA, userId: outsider };
const hash = (s: string) => createHash("sha256").update(s).digest();
const content = "Refunds are issued within 14 days.";
type Started = Extract<chat.Admission, { kind: "started" }>;
let evidenceA: InternalCitation, evidenceB: InternalCitation;

async function seed(actor: chat.ChatActor, recipe: string): Promise<InternalCitation> {
  const doc = randomUUID(), chunk = randomUUID();
  await withTenant(actor.workspaceId, async tx => {
    await tx.execute(sql`INSERT INTO index_configs
      (id, workspace_id, name, chunk_strategy, chunk_size, chunk_overlap, embedding_provider, embedding_model, config_hash, is_default)
      VALUES (${recipe}, ${actor.workspaceId}, 'default', 'recursive', 512, 64, 'scripted', 'test', ${hash(recipe)}, true)`);
    await tx.execute(sql`INSERT INTO documents
      (id, workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key, status)
      VALUES (${doc}, ${actor.workspaceId}, ${actor.userId}, 'policy.txt', 'text/plain', ${content.length}, ${hash(content)}, ${doc}, 'ready')`);
    await tx.execute(sql`INSERT INTO document_index_status (workspace_id, document_id, index_config_id, status, chunk_count)
      VALUES (${actor.workspaceId}, ${doc}, ${recipe}, 'ready', 1)`);
    await tx.execute(sql`INSERT INTO chunks
      (id, workspace_id, document_id, index_config_id, ordinal, content, content_sha256, token_count, char_start, char_end, page_start, page_end)
      VALUES (${chunk}, ${actor.workspaceId}, ${doc}, ${recipe}, 0, ${content}, ${hash(content)}, 8, 0, ${content.length}, 3, 3)`);
  });
  return { ordinal: 1, chunkId: chunk, documentId: doc, filename: "policy.txt", pageStart: 3, pageEnd: 3, snippet: content, score: 0.5 };
}

beforeAll(async () => {
  for (const user of [owner, member, viewer, outsider]) {
    await db.execute(sql`INSERT INTO users (id, email, password_hash, display_name)
      VALUES (${user}, ${user + "@chat.test"}, 'test-only', 'Chat test')`);
  }
  for (const ws of [wsA, wsB]) {
    await db.execute(sql`INSERT INTO workspaces (id, name, slug, created_by)
      VALUES (${ws}, 'Chat test', ${"chat-" + ws}, ${owner})`);
    await db.execute(sql`INSERT INTO workspace_members (workspace_id, user_id, role) VALUES (${ws}, ${owner}, 'owner')`);
  }
  await db.execute(sql`INSERT INTO workspace_members (workspace_id, user_id, role) VALUES
    (${wsA}, ${member}, 'member'), (${wsA}, ${viewer}, 'viewer')`);
  evidenceA = await seed(a, cfgA);
  evidenceB = await seed(b, cfgB);
});
afterAll(async () => {
  // Runs and turns have recipe FKs; remove test tenants using the same cascade
  // used by workspace cleanup. No unscoped truncate or owner bypass.
  try {
    await db.execute(sql`DELETE FROM workspaces WHERE id IN (${wsA}, ${wsB})`);
    await db.execute(sql`DELETE FROM users WHERE id IN (${owner}, ${member}, ${viewer}, ${outsider})`);
  } finally { await closeDb(); }
});

const input = (question = "How long do refunds take?", id = randomUUID(), topK = 5) =>
  sendMessageBody.parse({ id, content: question, pipeline: { topK } });
async function begin(actor = a, cid?: string, request = input()): Promise<Started> {
  const result = await chat.prepareTurn(actor, cid ?? (await chat.createConversation(actor)).id, request);
  expect(result.kind).toBe("started");
  return result as Started;
}
function final(start: Started, citation = evidenceA): InternalFinal {
  return {
    runId: start.runId, answer: "Refunds are issued within 14 days [1].", refused: false,
    refusalReason: null, grounded: true, regenerations: 0, truncated: false,
    route: "in_scope", latencyMs: 123, citations: [citation],
  };
}
const canned = "Hello! I answer questions using the documents in your workspace. Ask me something about them.";
function chitchat(start: Started): InternalFinal {
  return { ...final(start), answer: canned, grounded: null, route: "chitchat", citations: [] };
}
function refusal(start: Started): InternalFinal {
  return { ...final(start), answer: "There is not enough evidence.", refused: true,
    refusalReason: "ungrounded", grounded: false, regenerations: 1, citations: [] };
}
async function recordRun(actor: chat.ChatActor, start: Started, verification = true) {
  const config = { request_id: start.identity.requestId, top_k: start.request.pipeline_config.top_k,
    ...(verification ? { verify: { max_regenerations: 1 } } : {}) };
  await withTenant(actor.workspaceId, tx => tx.execute(sql`
    INSERT INTO query_runs (id, workspace_id, source, index_config_id, pipeline_config, question)
    VALUES (${start.runId}, ${actor.workspaceId}, 'chat', ${start.request.index_config_id},
      ${JSON.stringify(config)}::jsonb, ${start.request.question})
  `));
}
async function persistRun(actor: chat.ChatActor, start: Started, result: InternalFinal) {
  await withTenant(actor.workspaceId, async tx => {
    await tx.execute(sql`
      UPDATE query_runs SET status = 'succeeded', answer = ${result.answer}, refused = ${result.refused},
        grounded = ${result.grounded}, regenerations = ${result.regenerations}, latency_ms = ${result.latencyMs},
        pipeline_config = pipeline_config || ${JSON.stringify({ agent: { route: result.route ?? "none" }, grounded_status: result.grounded === true ? "verified" : result.grounded === false ? "unsupported" : "not_verified" })}::jsonb,
        cost_usd = 0.00125, finished_at = now() WHERE id = ${start.runId}
    `);
    await tx.execute(sql`INSERT INTO llm_calls (workspace_id, run_id, purpose, provider, model, price_known)
      VALUES (${actor.workspaceId}, ${start.runId}, 'classify', 'scripted', 'test', false)`);
  });
}
async function streaming(actor: chat.ChatActor, start: Started, result = final(start)) {
  await recordRun(actor, start);
  await chat.markStreaming(actor, start.identity, start.runId);
  await persistRun(actor, start, result);
}
const view = (actor: chat.ChatActor, start: Started) =>
  chat.getTurn(actor, start.identity.conversationId, start.identity.userMessageId);
async function counts(actor: chat.ChatActor, start: Started) {
  return withTenant(actor.workspaceId, async tx => {
    const result = await tx.execute(sql`SELECT
      (SELECT count(*)::int FROM messages WHERE conversation_id = ${start.identity.conversationId}) AS messages,
      (SELECT count(*)::int FROM message_citations WHERE message_id = ${start.messageId}) AS citations`);
    return result.rows[0];
  });
}

describe("tenant-scoped chat persistence", () => {
  it("keeps conversations private, even from other workspace members", async () => {
    const cid = (await chat.createConversation(m, "Private")).id;
    expect(await chat.getConversation(m, cid)).toMatchObject({ title: "Private" });
    for (const actor of [a, b, v, o]) {
      await expect(chat.getConversation(actor, cid)).rejects.toMatchObject({ status: 404 });
      await expect(chat.listTurns(actor, cid)).rejects.toMatchObject({ status: 404 });
    }
    expect((await chat.listConversations(a)).some(c => c.id === cid)).toBe(false);
    await expect(chat.createConversation(v)).rejects.toMatchObject({ status: 403 });
    await expect(chat.createConversation(o)).rejects.toMatchObject({ status: 404 });
  });

  it("atomically creates a paired message and pins recipe, question, top-k", async () => {
    const start = await begin(a, undefined, input("Refund policy?", undefined, 7));
    expect(start.request).toEqual({ question: "Refund policy?", conversation: [], index_config_id: cfgA,
      pipeline_config: { top_k: 7 } });
    expect(await view(a, start)).toMatchObject({ status: "pending", answer: "", citations: [], final: null });
    expect(await counts(a, start)).toEqual({ messages: 2, citations: 0 });
    expect(await db.select().from(chatTurns)).toHaveLength(0);
    expect(await withTenant(wsB, tx => tx.select().from(chatTurns))).toHaveLength(0);
    await expect(chat.heartbeatTurn(b, start.identity)).rejects.toMatchObject({ status: 404 });
    await chat.failTurn(a, start.identity, "cancelled");
  });

  it("serializes duplicate and different IDs within one conversation", async () => {
    const cid = (await chat.createConversation(a)).id;
    const request = input();
    const results = await Promise.allSettled([chat.prepareTurn(a, cid, request), chat.prepareTurn(a, cid, request)]);
    expect(results.filter(r => r.status === "fulfilled")).toHaveLength(1);
    expect(results.filter(r => r.status === "rejected")).toHaveLength(1);
    const rejected = results.find(r => r.status === "rejected") as PromiseRejectedResult;
    expect(rejected.reason).toMatchObject({ code: "message_in_progress" });
    const start = (results.find(r => r.status === "fulfilled") as PromiseFulfilledResult<Started>).value;
    await expect(chat.prepareTurn(a, cid, input())).rejects.toMatchObject({ code: "conversation_busy" });
    expect(await counts(a, start)).toEqual({ messages: 2, citations: 0 });
    await chat.failTurn(a, start.identity, "cancelled");
    expect(await chat.prepareTurn(a, cid, request)).toMatchObject({ kind: "replay", turn: { messageId: start.messageId, status: "failed" } });
    await expect(chat.prepareTurn(a, cid, input("different", request.id))).rejects.toMatchObject({ status: 422 });
    await expect(chat.prepareTurn(a, cid, input(request.content, request.id, 6))).rejects.toMatchObject({ status: 422 });
  });

  it("a UUID collision across conversations or tenants never creates a partial message", async () => {
    const request = input();
    const one = await begin(a, undefined, request);
    for (const actor of [a, b]) {
      const cid = (await chat.createConversation(actor)).id;
      await expect(chat.prepareTurn(actor, cid, request)).rejects.toMatchObject({ code: "message_id_unavailable" });
      const result = await withTenant(actor.workspaceId, tx => tx.execute(sql`SELECT id FROM messages WHERE conversation_id = ${cid}`));
      expect(result.rows).toHaveLength(0);
    }
    await chat.failTurn(a, one.identity, "cancelled");
  });

  it("rejects cross-tenant recipe references at the database constraint", async () => {
    const start = await begin();
    await expect(withTenant(wsA, tx => tx.execute(sql`
      UPDATE chat_turns SET index_config_id = ${cfgB} WHERE user_message_id = ${start.identity.userMessageId}
    `))).rejects.toThrow();
    await chat.failTurn(a, start.identity, "cancelled");
  });

  it("keeps a pinned recipe protected from standalone deletion at commit", async () => {
    const start = await begin(b);
    await expect(withTenant(wsB, tx => tx.execute(sql`
      DELETE FROM index_configs WHERE workspace_id = ${wsB} AND id = ${cfgB}
    `))).rejects.toThrow();
    expect(await view(b, start)).toMatchObject({ status: "pending" });
    await chat.failTurn(b, start.identity, "cancelled");
  });

  it("checks recorded spend, but terminal replay is free", async () => {
    const start = await begin();
    await chat.failTurn(a, start.identity, "cancelled");
    await db.execute(sql`UPDATE workspaces SET settings = '{"daily_budget_usd":0}'::jsonb WHERE id = ${wsA}`);
    try {
      expect(await chat.prepareTurn(a, start.identity.conversationId,
        input(start.request.question, start.identity.userMessageId))).toMatchObject({ kind: "replay" });
      await expect(chat.prepareTurn(a, start.identity.conversationId, input())).rejects.toMatchObject({ status: 429, code: "daily_budget_exceeded" });
    } finally {
      await db.execute(sql`UPDATE workspaces SET settings = '{}'::jsonb WHERE id = ${wsA}`);
    }
  });

  it("heartbeat recovers a live lease; stale attempt cannot finish after replacement", async () => {
    const start = await begin();
    const age = () => withTenant(wsA, tx => tx.execute(sql`UPDATE chat_turns SET heartbeat_at = now() - interval '5 minutes'
      WHERE user_message_id = ${start.identity.userMessageId}`));
    await age();
    expect(await chat.heartbeatTurn(a, start.identity)).toBe(true);
    await expect(chat.prepareTurn(a, start.identity.conversationId, input())).rejects.toMatchObject({ code: "conversation_busy" });
    await age();
    const next = await begin(a, start.identity.conversationId);
    expect(await view(a, start)).toMatchObject({ status: "failed", errorCode: "stale_turn", answer: "" });
    expect(await chat.heartbeatTurn(a, start.identity)).toBe(false);
    expect(await chat.failTurn(a, start.identity, "cancelled")).toBe(false);
    await expect(chat.finishTurn(a, start.identity, final(start))).rejects.toMatchObject({ code: "turn_not_active" });
    await chat.failTurn(a, next.identity, "cancelled");
  });
});

describe("durable verified finalization", () => {
  it("requires an actual correctly bound, verification-enabled run before streaming", async () => {
    const start = await begin();
    await expect(chat.markStreaming(a, start.identity, randomUUID())).rejects.toMatchObject({ code: "run_integrity" });
    await expect(chat.markStreaming(a, start.identity, start.runId)).rejects.toMatchObject({ code: "run_integrity" });
    await recordRun(a, start, false);
    await expect(chat.markStreaming(a, start.identity, start.runId)).rejects.toMatchObject({ code: "run_integrity" });
    expect(await view(a, start)).toMatchObject({ status: "pending", answer: "" });
    await chat.failTurn(a, start.identity, "cancelled");
  });

  it("commits source, message, cost flags and run linkage; replays exactly once", async () => {
    const start = await begin();
    const result = final(start);
    await streaming(a, start, result);
    const finished = await chat.finishTurn(a, start.identity, result);
    expect(finished).toMatchObject({ status: "complete", answer: result.answer, final: {
      runId: start.runId, grounded: true, costUsd: 0.00125, priceKnown: false,
    }, citations: [{ ordinal: 1, documentId: evidenceA.documentId, page: 3, snippet: content }] });
    expect(await counts(a, start)).toEqual({ messages: 2, citations: 1 });
    const link = await withTenant(wsA, tx => tx.execute(sql`SELECT conversation_id, message_id FROM query_runs WHERE id = ${start.runId}`));
    expect(link.rows[0]).toEqual({ conversation_id: start.identity.conversationId, message_id: start.messageId });
    expect(await chat.prepareTurn(a, start.identity.conversationId,
      input(start.request.question, start.identity.userMessageId))).toEqual({ kind: "replay", turn: finished });
    expect(await chat.failTurn(a, start.identity, "cancelled")).toBe(false);
    await expect(chat.finishTurn(a, start.identity, result)).rejects.toMatchObject({ code: "turn_not_active" });
    expect(await counts(a, start)).toEqual({ messages: 2, citations: 1 });
  });

  it("blocks new admission when recorded positive spend reaches a nonzero daily cap", async () => {
    const start = await begin();
    await streaming(a, start);
    await chat.finishTurn(a, start.identity, final(start));
    await db.execute(sql`UPDATE workspaces SET settings = '{"daily_budget_usd":0.001}'::jsonb WHERE id = ${wsA}`);
    try {
      await expect(chat.prepareTurn(a, start.identity.conversationId, input())).rejects.toMatchObject({ code: "daily_budget_exceeded" });
    } finally {
      await db.execute(sql`UPDATE workspaces SET settings = '{}'::jsonb WHERE id = ${wsA}`);
    }
  });

  it("rejects a citation outside the requested top-k even if it exists", async () => {
    const start = await begin(a, undefined, input("Refund policy?", undefined, 1));
    const result = { ...final(start), answer: "Refund within 14 days [2].", citations: [{ ...evidenceA, ordinal: 2 }] };
    await streaming(a, start, result);
    await expect(chat.finishTurn(a, start.identity, result)).rejects.toMatchObject({ code: "citation_integrity" });
    expect(await view(a, start)).toMatchObject({ status: "streaming", answer: "", citations: [] });
    await chat.failTurn(a, start.identity, "citation_integrity");
  });

  it("matches durable answer, grounded verdict and terminal status", async () => {
    const start = await begin();
    await recordRun(a, start);
    await chat.markStreaming(a, start.identity, start.runId);
    const result = final(start);
    await expect(chat.finishTurn(a, start.identity, result)).rejects.toMatchObject({ code: "run_integrity" });
    await persistRun(a, start, result);
    await expect(chat.finishTurn(a, start.identity, { ...result, answer: "Different claim [1]." })).rejects.toMatchObject({ code: "run_integrity" });
    await expect(chat.finishTurn(a, start.identity, { ...result, grounded: null })).rejects.toThrow(InternalProtocolError);
    await withTenant(wsA, tx => tx.execute(sql`UPDATE query_runs SET grounded = false WHERE id = ${start.runId}`));
    await expect(chat.finishTurn(a, start.identity, result)).rejects.toMatchObject({ code: "run_integrity" });
    expect(await view(a, start)).toMatchObject({ status: "streaming", answer: "", citations: [] });
    await chat.failTurn(a, start.identity, "run_integrity");
  });

  it.each(["foreign", "forged", "page", "deleted"] as const)("rejects %s evidence", async kind => {
    const start = await begin();
    const citation = kind === "foreign" ? evidenceB : { ...evidenceA };
    const bad = kind === "forged" ? { ...citation, snippet: "Forged source text" } :
      kind === "page" ? { ...citation, pageStart: 2 } : citation;
    const result = final(start, bad);
    await streaming(a, start, result);
    if (kind === "deleted") await withTenant(wsA, tx => tx.execute(sql`UPDATE documents SET deleted_at = now() WHERE id = ${evidenceA.documentId}`));
    try {
      await expect(chat.finishTurn(a, start.identity, result)).rejects.toMatchObject({ code: "citation_integrity" });
      expect(await view(a, start)).toMatchObject({ status: "streaming", answer: "", final: null, citations: [] });
    } finally {
      if (kind === "deleted") await withTenant(wsA, tx => tx.execute(sql`UPDATE documents SET deleted_at = NULL WHERE id = ${evidenceA.documentId}`));
    }
    await chat.failTurn(a, start.identity, "citation_integrity");
  });

  it("rolls back earlier citation inserts when a later source fails", async () => {
    const start = await begin();
    // Add a second source in this recipe with a larger ID; choose the valid
    // source first by sorting both IDs exactly as the repository does.
    const secondChunk = randomUUID();
    await withTenant(wsA, tx => tx.execute(sql`INSERT INTO chunks
      (id, workspace_id, document_id, index_config_id, ordinal, content, content_sha256, token_count, char_start, char_end, page_start, page_end)
      VALUES (${secondChunk}, ${wsA}, ${evidenceA.documentId}, ${cfgA}, 1, ${content}, ${hash(content)}, 8, 0, ${content.length}, 3, 3)`));
    const [first, second] = [evidenceA, { ...evidenceA, chunkId: secondChunk }].sort((x,y) => x.chunkId.localeCompare(y.chunkId));
    const result = { ...final(start), answer: "Refund within 14 days [1] [2].", citations: [
      { ...first!, ordinal: 1 }, { ...second!, ordinal: 2, snippet: "forged" },
    ] };
    await streaming(a, start, result);
    try {
      await expect(chat.finishTurn(a, start.identity, result)).rejects.toMatchObject({ code: "citation_integrity" });
      expect(await counts(a, start)).toEqual({ messages: 2, citations: 0 });
      expect(await view(a, start)).toMatchObject({ status: "streaming", final: null, answer: "" });
    } finally {
      await withTenant(wsA, tx => tx.execute(sql`DELETE FROM chunks WHERE id = ${secondChunk}`));
    }
    await chat.failTurn(a, start.identity, "citation_integrity");
  });

  it("persists a refusal and bounded completed history without failed turns", async () => {
    const cid = (await chat.createConversation(a)).id;
    const start = await begin(a, cid, input("Unanswerable question"));
    const result = refusal(start);
    await streaming(a, start, result);
    expect(await chat.finishTurn(a, start.identity, result)).toMatchObject({ status: "refused", final: { grounded: false, refusalReason: "ungrounded" }, citations: [] });
    for (let i=0; i<4; i++) {
      const next = await begin(a, cid, input("hello " + i + " 😀"));
      const answer = chitchat(next);
      await streaming(a, next, answer);
      await chat.finishTurn(a, next.identity, answer);
    }
    const failed = await begin(a, cid, input("failed question"));
    await chat.failTurn(a, failed.identity, "cancelled");
    const next = await begin(a, cid);
    expect(next.request.conversation).toEqual([1,2,3].flatMap(i => [
      { role: "user", content: "hello " + i + " 😀" }, { role: "assistant", content: canned },
    ]));
    expect((await chat.listTurns(a, cid, 2)).map(t => t.status)).toEqual(["failed", "pending"]);
    await chat.failTurn(a, next.identity, "cancelled");
  });

  it("revoked membership prevents final publication but exact attempt cleanup still works", async () => {
    const start = await begin(m);
    await streaming(m, start);
    await db.execute(sql`UPDATE workspace_members SET role = 'viewer' WHERE workspace_id = ${wsA} AND user_id = ${member}`);
    try {
      await expect(chat.finishTurn(m, start.identity, final(start))).rejects.toMatchObject({ status: 403 });
      expect(await chat.failTurn(m, start.identity, "membership_revoked")).toBe(true);
      expect(await view(m, start)).toMatchObject({ status: "failed", answer: "", citations: [] });
    } finally {
      await db.execute(sql`UPDATE workspace_members SET role = 'member' WHERE workspace_id = ${wsA} AND user_id = ${member}`);
    }
  });

  it("cannot use a different attempt identity or overwrite a terminal turn", async () => {
    const start = await begin();
    const forged = { ...start.identity, requestId: randomUUID() };
    await expect(chat.failTurn(a, forged, "private db message")).rejects.toMatchObject({ code: "turn_not_active" });
    expect(await chat.failTurn(a, start.identity, "private db message")).toBe(true);
    expect(await view(a, start)).toMatchObject({ status: "failed", errorCode: "internal_error" });
  });
});

// Same real tenant fixtures and repository; only the already-tested private
// AI stream is scripted. No live provider credentials or unscoped DB writes.
describe("chat stream coordinator with real PostgreSQL", () => {
  function harness(mode: "success" | "forged" | "cancel" = "success", disconnect = false) {
    let started: Started | undefined;
    let opens = 0;
    const events: { name: PublicEventName; data: unknown }[] = [];
    const observed: chat.TurnView[] = [];
    const persistence: ChatPersistence = {
      ...chat,
      async prepareTurn(...args) {
        const admitted = await chat.prepareTurn(...args);
        if (admitted.kind === "started") started = admitted;
        return admitted;
      },
    };
    const ai: AiClient = {
      async open(request, context, signal) {
        opens++;
        const attempt = started!;
        expect(request).toEqual(attempt.request);
        expect(context).toEqual({ ...a, requestId: attempt.identity.requestId });
        return {
          events: (async function* () {
            await recordRun(a, attempt);
            yield { name: "run.started" as const, data: { runId: attempt.runId, cache: "none" as const } };
            if (mode === "cancel") {
              await new Promise<void>(resolve => {
                if (signal.aborted) resolve();
                else signal.addEventListener("abort", () => resolve(), { once: true });
              });
              await withTenant(wsA, tx => tx.execute(sql`
                UPDATE query_runs SET status = 'failed', error = 'cancelled', finished_at = now()
                WHERE id = ${attempt.runId}
              `));
              throw new AiUpstreamError("aborted");
            }
            const result = final(attempt, mode === "forged" ? { ...evidenceA, snippet: "fabricated source" } : evidenceA);
            await persistRun(a, attempt, result);
            yield { name: "final" as const, data: result };
          })(),
          close() {},
        };
      },
    };
    const service = new ChatService(persistence, ai);
    const sink: ChatSink = {
      open() {},
      async send(name, data) {
        if (disconnect) return false;
        events.push({ name, data });
        if (name === "token" && started) observed.push(await view(a, started));
        return true;
      },
      end() {},
    };
    return { service, sink, events, observed, get opens() { return opens; }, get started() { return started!; } };
  }

  it("publishes only after the paired assistant, citations and run are committed", async () => {
    const h = harness();
    const cid = (await chat.createConversation(a)).id;
    await h.service.submit(a, cid, input(), h.sink);
    expect(h.events.map(e => e.name)).toEqual(["message.accepted", "run.started", "token", "citations", "message.completed"]);
    expect(h.observed[0]).toMatchObject({ status: "complete", final: { grounded: true }, citations: [{ documentId: evidenceA.documentId }] });
    expect(await view(a, h.started)).toMatchObject({ status: "complete", answer: final(h.started).answer });
    expect(h.service.registry.size).toBe(0);
  });

  it("continues a disconnected request and replays it without another provider call", async () => {
    const h = harness("success", true);
    const cid = (await chat.createConversation(a)).id;
    const question = input();
    await h.service.submit(a, cid, question, h.sink);
    expect(await view(a, h.started)).toMatchObject({ status: "complete", final: { grounded: true } });
    const replayed: PublicEventName[] = [];
    await h.service.submit(a, cid, question, { open() {}, async send(name) { replayed.push(name); return true; }, end() {} });
    expect(replayed).toEqual(["message.accepted", "token", "citations", "message.completed"]);
    expect(h.opens).toBe(1);
    expect(await counts(a, h.started)).toEqual({ messages: 2, citations: 1 });
  });

  it("persists an explicit Stop and never publishes a partial answer", async () => {
    const h = harness("cancel");
    const cid = (await chat.createConversation(a)).id;
    const question = input();
    const running = h.service.submit(a, cid, question, h.sink);
    try {
      const deadline = Date.now() + 3000;
      while (!h.events.some(e => e.name === "run.started") && Date.now() < deadline) await delay(5);
      expect(h.events.some(e => e.name === "run.started")).toBe(true);
      expect(await h.service.cancel(a, cid, question.id)).toEqual({ status: "requested" });
      await running;
      expect(await view(a, h.started)).toMatchObject({ status: "failed", errorCode: "cancelled", answer: "", citations: [] });
      expect(h.events.map(e => e.name)).toEqual(["message.accepted", "run.started", "error"]);
    } finally {
      // Ensure a failing test cannot leave the scripted provider waiting forever.
      h.service.registry.cancel(a, cid, question.id);
      await running;
    }
  });

  it("turns an invalid citation at finalization into a durable opaque failure", async () => {
    const h = harness("forged");
    await h.service.submit(a, (await chat.createConversation(a)).id, input(), h.sink);
    expect(await view(a, h.started)).toMatchObject({ status: "failed", errorCode: "citation_integrity", answer: "", citations: [], final: null });
    expect(h.events.map(e => e.name)).toEqual(["message.accepted", "run.started", "error"]);
    expect(h.events.at(-1)?.data).toMatchObject({ code: "citation_integrity", recorded: true });
  });
});
