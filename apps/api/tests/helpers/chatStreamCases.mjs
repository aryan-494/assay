import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { createServer } from "node:http";
import { setTimeout as delay } from "node:timers/promises";
import { randomUUID } from "node:crypto";
import { AppError } from "../../src/lib/errors.ts";
import { AiUpstreamError } from "../../src/integrations/aiClient.ts";
import { BrowserChannel, encodePublicFrame } from "../../src/modules/chat/chat.channel.ts";
import { ChatRegistry } from "../../src/modules/chat/chat.registry.ts";
import { ChatService } from "../../src/modules/chat/chat.service.ts";

const actor = { workspaceId: randomUUID(), userId: randomUUID() };
const foreign = { ...actor, userId: randomUUID() };
const cid = randomUUID(), mid = randomUUID(), messageId = randomUUID(), runId = randomUUID();
const identity = { conversationId: cid, userMessageId: mid, requestId: randomUUID() };
const input = { id: mid, content: "Refund?", topK: 5 };
const request = { question: input.content, conversation: [], index_config_id: randomUUID(), pipeline_config: { top_k: 5 } };
const final = { runId, answer: "Customers can get refunds within 14 days [1].", refused: false,
  refusalReason: null, grounded: true, regenerations: 0, truncated: false, route: "in_scope", latencyMs: 20,
  citations: [{ ordinal: 1, chunkId: randomUUID(), documentId: randomUUID(), filename: "policy.pdf", pageStart: 1, pageEnd: 1, snippet: "14 days", score: .5 }] };
const start = { name: "run.started", data: { runId, cache: "none" } };
const step = { name: "step.started", data: { node: "classify" } };
const done = { name: "final", data: final };

const deferred = () => {
  let resolve, reject;
  const promise = new Promise((a,b) => { resolve = a; reject = b; });
  return { promise, resolve, reject };
};
async function until(predicate, timeout = 1500) {
  const start = Date.now();
  while (!predicate()) {
    if (Date.now() - start > timeout) throw new Error("timed out waiting for assertion");
    await delay(2);
  }
}
function waitAbort(signal) {
  return new Promise((_, reject) => {
    const abort = () => reject(new AiUpstreamError("aborted"));
    if (signal.aborted) abort();
    else signal.addEventListener("abort", abort, { once: true });
  });
}
function world({ events = [start, step, done], options = {}, registry, sinkType } = {}) {
  const state = { opens: 0, streamCloses: 0, finished: 0, failed: 0, heartbeat: 0, admitted: 0,
    channelOpened: 0, channelEnded: 0, failures: [], sent: [], status: "pending", signal: undefined,
    turn: null, errorCode: null };
  function view() {
    const completed = state.status === "complete";
    return { userMessageId: mid, messageId, conversationId: cid, question: input.content,
      answer: completed ? final.answer : "", status: state.status, createdAt: new Date(0).toISOString(),
      final: completed ? { runId, grounded: true, refusalReason: null, regenerations: 0, route: "in_scope",
        truncated: false, latencyMs: 20, costUsd: .01, priceKnown: true } : null,
      errorCode: state.errorCode,
      citations: completed ? [{ ordinal: 1, documentId: final.citations[0].documentId,
        chunkId: final.citations[0].chunkId, filename: "policy.pdf", page: 1, snippet: "14 days", score: .5 }] : [],
    };
  }
  const repo = {
    async prepareTurn() { state.admitted++; return { kind: "started", identity, messageId, runId, request }; },
    async markStreaming(_actor, _identity, id) { assert.equal(id, runId); state.status = "streaming"; },
    async heartbeatTurn() { state.heartbeat++; return true; },
    async finishTurn() { state.finished++; state.status = "complete"; return view(); },
    async failTurn(_actor, _identity, code) { state.failed++; state.status = "failed"; state.errorCode = code; return true; },
    async getTurn(who, conv, userMessageId) {
      if (who.userId !== actor.userId || who.workspaceId !== actor.workspaceId || conv !== cid || userMessageId !== mid) {
        throw new AppError(404, "not_found", "Not Found");
      }
      return view();
    },
  };
  const ai = {
    async open(req, ctx, signal) {
      assert.deepEqual(req, request); assert.equal(ctx.requestId, identity.requestId);
      state.opens++; state.signal = signal;
      return { events: typeof events === "function" ? events(signal) : (async function* () { yield* events; })(),
        close() { state.streamCloses++; } };
    },
  };
  const sink = {
    open() { state.channelOpened++; },
    async send(name, data) {
      if (sinkType === "throw") throw new Error("socket gone");
      if (sinkType === "disconnect") return false;
      state.sent.push({ name, data }); return true;
    },
    end() { state.channelEnded++; },
  };
  const service = new ChatService(repo, ai, registry, { heartbeatMs: 1000, ...options,
    onFailure(code, stage) { state.failures.push([code, stage]); } });
  const run = () => service.submit(actor, cid, input, sink);
  const names = () => state.sent.map(e => e.name);
  return { state, repo, ai, sink, service, run, names, view };
}

class FakeResponse extends EventEmitter {
  destroyed = false; writableEnded = false; statusCode = 0;
  headers = new Map(); frames = []; writable = true;
  setHeader(k,v) { this.headers.set(k.toLowerCase(), v); }
  flushHeaders() {}
  write(frame) { this.frames.push(frame); return this.writable; }
  end() { this.writableEnded = true; this.emit("close"); }
  destroy() { this.destroyed = true; this.emit("close"); }
}

export function registerChatStreamTests(test) {
  test("pre-admission failures are ordinary HTTP problems and release the slot", async () => {
    const w = world();
    w.repo.prepareTurn = async () => { throw new AppError(429, "daily_budget_exceeded", "Too Many Requests"); };
    await assert.rejects(w.run(), { code: "daily_budget_exceeded" });
    assert.equal(w.state.channelOpened, 0);
    assert.equal(w.state.opens, 0);
    assert.equal(w.service.registry.size, 0);
    w.repo.prepareTurn = async () => { throw new Error("PRIVATE SQL question params"); };
    await assert.rejects(w.run(), { code: "persistence_failed", message: "The answer could not be started." });
  });

  test("final text and citations are withheld until durable commit; commit wins Stop race", async () => {
    const w = world();
    const gate = deferred(), entered = deferred();
    const finish = w.repo.finishTurn;
    w.repo.finishTurn = async (...args) => { entered.resolve(); await gate.promise; return finish(...args); };
    const run = w.run();
    await entered.promise;
    assert.equal(w.service.registry.cancel(foreign, cid, mid), "not_local");
    assert.deepEqual(w.names(), ["message.accepted", "run.started", "step.started"]);
    assert.deepEqual(await w.service.cancel(actor, cid, mid), { status: "finishing" });
    gate.resolve();
    await run;
    assert.deepEqual(w.names(), ["message.accepted", "run.started", "step.started", "token", "citations", "message.completed"]);
    assert.deepEqual(w.state.sent.at(-1).data, { messageId, userMessageId: mid, status: "complete",
      runId, grounded: true, refusalReason: null, regenerations: 0, route: "in_scope", truncated: false,
      latencyMs: 20, costUsd: .01, priceKnown: true, replayed: false });
    assert.equal(w.state.finished, 1);
    assert.equal(w.state.failed, 0);
    assert.equal(w.service.registry.size, 0);
  });

  test("replay is a fresh public stream without another AI call or write", async () => {
    const w = world();
    w.state.status = "complete";
    w.repo.prepareTurn = async () => ({ kind: "replay", turn: w.view() });
    await w.run();
    assert.deepEqual(w.names(), ["message.accepted", "token", "citations", "message.completed"]);
    assert.equal(w.state.sent.at(-1).data.replayed, true);
    assert.equal(w.state.opens, 0);
    assert.equal(w.state.finished, 0);
    assert.equal(w.service.registry.size, 0);
  });

  test("failed replay emits one safe terminal problem and no tokens", async () => {
    const w = world();
    w.state.status = "failed";
    w.state.errorCode = "stale_turn";
    w.repo.prepareTurn = async () => ({ kind: "replay", turn: w.view() });
    await w.run();
    assert.deepEqual(w.names(), ["message.accepted", "error"]);
    assert.equal(w.state.sent.at(-1).data.code, "stale_turn");
    assert.equal(w.state.sent.at(-1).data.recorded, true);
    assert.equal(w.state.opens, 0);
  });

  for (const sinkType of ["disconnect", "throw"]) test(`browser ${sinkType} does not abort or prevent durable completion`, async () => {
    const w = world({ sinkType });
    await w.run();
    assert.equal(w.state.finished, 1);
    assert.equal(w.state.failed, 0);
    assert.equal(w.state.signal.aborted, false);
    assert.equal(w.state.status, "complete");
    assert.equal(w.state.channelEnded, 1);
  });

  test("explicit owned Stop aborts upstream, saves failure and emits no answer", async () => {
    const w = world({ events: async function* (signal) { yield start; await waitAbort(signal); } });
    const run = w.run();
    await until(() => w.state.status === "streaming");
    await assert.rejects(w.service.cancel(foreign, cid, mid), { status: 404 });
    assert.equal(w.state.signal.aborted, false);
    assert.deepEqual(await w.service.cancel(actor, cid, mid), { status: "requested" });
    await run;
    assert.equal(w.state.signal.aborted, true);
    assert.equal(w.state.errorCode, "cancelled");
    assert.equal(w.state.finished, 0);
    assert.deepEqual(w.names(), ["message.accepted", "run.started", "error"]);
    assert.equal(w.service.registry.size, 0);
    assert.deepEqual(await w.service.cancel(actor, cid, mid), { status: "already_terminal" });
  });

  test("Stop while waiting for upstream HTTP headers aborts without starting a run", async () => {
    const w = world();
    w.ai.open = async (_req, _ctx, signal) => { w.state.signal = signal; return waitAbort(signal); };
    const run = w.run();
    await until(() => w.state.signal);
    assert.deepEqual(await w.service.cancel(actor, cid, mid), { status: "requested" });
    await run;
    assert.deepEqual(w.names(), ["message.accepted", "error"]);
    assert.equal(w.state.errorCode, "cancelled");
  });

  test("revoked membership from heartbeat aborts even during silent upstream read", async () => {
    const w = world({ options: { heartbeatMs: 5 }, events: async function* (signal) { yield start; await waitAbort(signal); } });
    w.repo.heartbeatTurn = async () => { w.state.heartbeat++; throw new AppError(403, "forbidden", "Forbidden"); };
    const run = w.run();
    await until(() => w.state.failed === 1);
    await run;
    assert.equal(w.state.errorCode, "membership_revoked");
    assert.equal(w.state.signal.aborted, true);
    assert.equal(w.state.finished, 0);
  });

  test("heartbeat calls never overlap; finalization waits for in-flight DB heartbeat", async () => {
    const terminal = deferred(), hb = deferred();
    const w = world({ options: { heartbeatMs: 5 }, events: async function* () { yield start; await terminal.promise; yield done; } });
    w.repo.heartbeatTurn = async () => { w.state.heartbeat++; await hb.promise; return true; };
    const run = w.run();
    await until(() => w.state.heartbeat === 1);
    await delay(25);
    assert.equal(w.state.heartbeat, 1);
    terminal.resolve();
    await delay(10);
    assert.equal(w.state.finished, 0);
    hb.resolve();
    await run;
    assert.equal(w.state.finished, 1);
  });

  test("provider errors are reserialized with fixed public text and no private content", async () => {
    const w = world({ events: [start, { name: "error", data: { code: "llm_timeout", message: "SECRET provider detail" } }] });
    await w.run();
    assert.equal(w.state.errorCode, "llm_timeout");
    assert.equal(w.state.sent.at(-1).data.code, "llm_timeout");
    assert.equal(w.state.sent.at(-1).data.recorded, true);
    assert.ok(!JSON.stringify(w.state.sent).includes("SECRET"));
    assert.ok(!w.names().includes("token"));
  });

  for (const [label, events, code] of [
    ["missing terminal", [start, step], "upstream_truncated"],
    ["event after final", [start, done, step], "upstream_protocol_error"],
    ["wrong run", [{ ...start, data: { ...start.data, runId: randomUUID() } }], "upstream_protocol_error"],
    ["draft token", [start, { name: "token", data: { text: "draft" } }], "upstream_protocol_error"],
  ]) test(`rejects ${label} without final persistence or publication`, async () => {
    const w = world({ events });
    await w.run();
    assert.equal(w.state.finished, 0);
    assert.equal(w.state.errorCode, code);
    assert.ok(!w.names().includes("token"));
    assert.ok(!w.names().includes("message.completed"));
  });

  test("DB write failure never emits complete and cleanup reports if not durable", async () => {
    const w = world();
    w.repo.finishTurn = async () => { throw new Error("PRIVATE DB params"); };
    w.repo.failTurn = async () => { throw new Error("PRIVATE failure"); };
    await w.run();
    assert.equal(w.state.sent.at(-1).data.code, "persistence_failed");
    assert.equal(w.state.sent.at(-1).data.recorded, false);
    assert.ok(!JSON.stringify(w.state.sent).includes("PRIVATE"));
    assert.ok(!w.names().includes("token"));
    assert.deepEqual(w.state.failures, [["persistence_failed", "run"], ["persistence_failed", "cleanup"]]);
    assert.equal(w.service.registry.size, 0);
  });

  test("registry limits are scoped, released idempotently and refuse new reservations during drain", async () => {
    const registry = new ChatRegistry({ total: 2, perUser: 1, perWorkspace: 2 });
    const l1 = registry.reserve(actor, cid, mid);
    assert.throws(() => registry.reserve(actor, cid, mid), { code: "message_in_progress" });
    assert.throws(() => registry.reserve({ ...actor, workspaceId: randomUUID() }, randomUUID(), randomUUID()), { code: "chat_capacity" });
    assert.equal(registry.cancel(foreign, cid, mid), "not_local");
    const l2 = registry.reserve(foreign, cid, mid);
    assert.throws(() => registry.reserve({ workspaceId: randomUUID(), userId: randomUUID() }, cid, mid), { code: "chat_capacity" });
    l1.release(); l1.release();
    assert.equal(registry.size, 1);
    const drain = registry.drain(0);
    await until(() => l2.signal.aborted);
    assert.equal(l2.reason, "server_shutdown");
    assert.throws(() => registry.reserve(actor, cid, mid), { code: "server_shutdown" });
    l2.release();
    await drain;
    assert.equal(registry.size, 0);
  });

  test("shutdown cannot claim that a committing turn was cancelled", async () => {
    const registry = new ChatRegistry();
    const lease = registry.reserve(actor, cid, mid);
    assert.ok(lease.beginCommit());
    const drain = registry.drain(0);
    await delay(10);
    assert.equal(lease.signal.aborted, false);
    assert.equal(registry.cancel(actor, cid, mid), "finishing");
    lease.release();
    await drain;
  });

  test("public frame escapes injected newlines and event names are allowlisted", () => {
    const frame = encodePublicFrame(1, "token", { text: "a\n\nevent: error\ndata: secret 👩‍💻" });
    assert.equal(frame.split("\n").length, 5);
    assert.equal(JSON.parse(frame.split("\n")[2].slice(6)).text, "a\n\nevent: error\ndata: secret 👩‍💻");
    assert.throws(() => encodePublicFrame(1, "token\nevent: error", {}));
    assert.throws(() => encodePublicFrame(0, "token", {}));
  });

  test("channel honors backpressure, skips ping while blocked, and does not duplicate frames", async () => {
    const res = new FakeResponse();
    const channel = new BrowserChannel(res, 300, 5);
    res.writable = false;
    const pending = channel.send("run.started", { runId });
    await delay(20);
    assert.equal(res.frames.length, 1);
    res.writable = true;
    res.emit("drain");
    assert.equal(await pending, true);
    await channel.send("token", { text: "safe" });
    channel.end();
    assert.equal(res.frames.length, 2);
    assert.match(res.frames[0], /^id: 1\n/);
    assert.match(res.frames[1], /^id: 2\n/);
    assert.equal(res.listenerCount("drain"), 0);
    assert.equal(await channel.send("token", { text: "late" }), false);
  });

  test("slow subscriber is dropped within write timeout; no future frames accumulate", async () => {
    const res = new FakeResponse();
    const channel = new BrowserChannel(res, 10, 5);
    res.writable = false;
    const pending = channel.send("token", { text: "safe" });
    await until(() => res.destroyed);
    assert.equal(await pending, false);
    assert.equal(await channel.send("token", { text: "later" }), false);
    assert.equal(res.frames.length, 1);
    assert.equal(res.listenerCount("drain"), 0);
    channel.end();
  });

  test("ordinary socket close wakes blocked write immediately", async () => {
    const res = new FakeResponse();
    const channel = new BrowserChannel(res, 200, 5);
    res.writable = false;
    const pending = channel.send("token", { text: "safe" });
    res.destroy();
    assert.equal(await pending, false);
    assert.equal(res.listenerCount("drain"), 0);
  });

  test("idle keepalive is a comment and ending with a blocked ping destroys the socket", async () => {
    const res = new FakeResponse();
    const channel = new BrowserChannel(res, 300, 5);
    res.writable = false;
    channel.open();
    await until(() => res.frames.length > 0);
    assert.equal(res.frames[0], ": keep-alive\n\n");
    channel.end();
    assert.equal(res.destroyed, true);
    assert.equal(res.listenerCount("drain"), 0);
  });

  test("actual Node HTTP SSE keeps headers, sequence IDs and unicode", async () => {
    const server = createServer((_req, res) => {
      const channel = new BrowserChannel(res, 1000, 15_000);
      void (async () => {
        await channel.send("token", { text: "😀\nrefund" });
        await channel.send("message.completed", { status: "complete" });
        channel.end();
      })();
    });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    try {
      const { port } = server.address();
      const response = await fetch("http://127.0.0.1:" + port);
      assert.equal(response.status, 200);
      assert.equal(response.headers.get("content-type"), "text/event-stream; charset=utf-8");
      assert.equal(response.headers.get("cache-control"), "no-store, no-transform");
      assert.equal(response.headers.get("x-accel-buffering"), "no");
      assert.match(await response.text(), /^id: 1\nevent: token\ndata: \{"text":"😀\\nrefund"\}\n\nid: 2\nevent: message.completed/);
    } finally { await new Promise(resolve => server.close(resolve)); }
  });
}
