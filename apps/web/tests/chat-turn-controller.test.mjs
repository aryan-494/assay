import test from "node:test";
import assert from "node:assert/strict";
import { ChatTurnController, normalizeQuestion, threadItems } from "../src/lib/chat-turn-controller.ts";
import { ApiError } from "../src/lib/api-client.ts";
import { ANSWER, ASSISTANT, CID, CITE, COMPLETED, MID, OTHER, PROBLEM, RUN, TURN, WS, deferred } from "./fixtures.mjs";

const input = { id: MID, content: "Refund policy?", pipeline: { topK: 5 } };
const completed = { kind: "completed", answer: ANSWER, citations: [CITE], completion: COMPLETED };
const failed = { kind: "failed", problem: PROBLEM };
const active = { ...TURN, status: "streaming", answer: "", citations: [], final: null };
const storedFailure = { ...active, status: "failed", errorCode: PROBLEM.code };
const progress = { userMessageId: MID, messageId: ASSISTANT, runId: RUN, replayed: false,
  steps: [{ node: "verify", durationMs: null }] };
const tick = () => new Promise(resolve => setImmediate(resolve));

function world(overrides = {}) {
  const calls = [], states = [];
  let refreshes = 0;
  const api = {
    ask: (...args) => { calls.push(["ask", ...args]); return overrides.ask?.(...args) ?? Promise.resolve(completed); },
    turn: (...args) => { calls.push(["turn", ...args]); return overrides.turn?.(...args) ?? Promise.resolve(TURN); },
    cancel: (...args) => { calls.push(["cancel", ...args]); return overrides.cancel?.(...args) ?? Promise.resolve("requested"); },
  };
  const controller = new ChatTurnController(api, WS, CID, s => states.push(s), () => refreshes++);
  return { controller, calls, states, refreshes: () => refreshes };
}

test("question normalization matches Python-compatible API code points and preserves emoji", () => {
  assert.equal(normalizeQuestion(" \t Hello 😀\r\nthere\r  "), "Hello 😀\nthere");
  assert.equal(normalizeQuestion("😀".repeat(8000)), "😀".repeat(8000));
  for (const question of ["", "\uFEFF", " \t\n ", "😀".repeat(8001), "a\u202eb", "a\u0000b", "\ud800", "\udc00", "a\u2028b", "a\u0085b"])
    assert.equal(normalizeQuestion(question), null);
  assert.equal(normalizeQuestion("\uFEFFhello\uFEFF"), "\uFEFFhello\uFEFF");
});

test("synchronously reserves delivery, immutable request, only progress before clean terminal result", async () => {
  const d = deferred();
  const w = world({ ask: (_ws, _cid, _body, onProgress) => { onProgress(progress); return d.promise; } });
  const c = w.controller;
  const raw = { ...input, content: "  Refund policy? ", pipeline: { topK: 5 } };
  assert.equal(c.start(raw), true);
  assert.equal(c.start({ ...input, id: OTHER }), false);
  raw.content = "different"; raw.pipeline.topK = 20;
  assert.deepEqual(w.calls[0][3], input);
  assert.ok(Object.isFrozen(w.calls[0][3].pipeline));
  assert.equal(c.snapshot.attempt.phase, "sending");
  assert.equal(c.snapshot.attempt.turn, null);
  assert.deepEqual(c.snapshot.attempt.progress, progress);
  assert.equal(w.states.some(s => JSON.stringify(s).includes(ANSWER)), false);
  d.resolve(completed); await tick();
  assert.equal(c.snapshot.attempt.phase, "settled");
  assert.equal(c.snapshot.attempt.turn.answer, ANSWER);
  assert.deepEqual(c.snapshot.attempt.turn.final, TURN.final);
  assert.equal(c.canStart(), false, "wait for saved history before a different question");
  c.observeHistory([TURN]);
  assert.equal(c.canStart(), true);
  assert.equal(w.refreshes(), 1);
});

test("invalid input and outstanding durable turn prevent a new POST", () => {
  const { controller: c, calls } = world();
  for (const value of ["", "x\u0000", "x".repeat(8001)]) assert.equal(c.start({ ...input, content: value }), false);
  assert.equal(c.start({ ...input, pipeline: { topK: 21 } }), false);
  c.observeHistory([active]);
  assert.equal(c.start({ ...input, id: OTHER }), false);
  c.observeHistory([TURN]);
  assert.equal(c.start(input), false);
  assert.equal(calls.length, 0);
});

test("disconnection stays uncertain, manual retry uses the original id and exact body", async () => {
  let n = 0;
  const w = world({ ask: () => ++n === 1 ? Promise.reject(new Error("private upstream text")) : Promise.resolve(completed) });
  const c = w.controller;
  c.start(input); await tick();
  assert.equal(c.snapshot.attempt.phase, "uncertain");
  assert.equal(c.snapshot.attempt.turn, null);
  assert.doesNotMatch(c.snapshot.attempt.notice, /private upstream text/);
  assert.equal(w.calls.length, 1, "no automatic resubmission");
  assert.equal(c.retry(), true);
  assert.equal(c.retry(), false);
  await tick();
  assert.deepEqual(w.calls[0].slice(1,4), w.calls[1].slice(1,4));
  assert.equal(c.snapshot.attempt.turn.answer, ANSWER);
});

test("exact GET recovers admitted work, then durable final; no second POST", async () => {
  const w = world({ ask: () => Promise.reject(new Error("network")), turn: () => Promise.resolve(active) });
  const c = w.controller;
  c.start(input); await tick();
  await c.checkStatus();
  assert.equal(c.snapshot.attempt.phase, "waiting");
  assert.equal(c.snapshot.attempt.turn.answer, "");
  assert.equal(c.retry(), false);
  assert.deepEqual(w.calls[1].slice(1,4), [WS,CID,MID]);
  c.observeHistory([TURN]);
  assert.equal(c.snapshot.attempt.phase, "settled");
  assert.deepEqual(c.snapshot.attempt.turn, TURN);
  assert.equal(c.canStart(), true);
  assert.equal(w.calls.filter(call => call[0] === "ask").length, 1);
});

test("history can recover a disconnected result without another POST or GET", async () => {
  const w = world({ ask: () => Promise.reject(new Error("network")) });
  w.controller.start(input); await tick();
  w.controller.observeHistory([TURN]);
  assert.equal(w.controller.snapshot.attempt.phase, "settled");
  assert.equal(w.controller.snapshot.attempt.turn.answer, ANSWER);
  assert.equal(w.calls.length, 1);
});

test("a recorded failure is terminal; an unrecorded failure is uncertain and never publishes text", async () => {
  const a = world({ ask: () => Promise.resolve(failed) });
  a.controller.start(input); await tick();
  assert.equal(a.controller.snapshot.attempt.phase, "settled");
  assert.equal(a.controller.snapshot.attempt.turn.status, "failed");
  assert.equal(a.controller.snapshot.attempt.turn.answer, "");
  a.controller.observeHistory([storedFailure]);
  assert.equal(a.controller.canStart(), true);
  const b = world({ ask: () => Promise.resolve({ ...failed, problem: { ...PROBLEM, recorded: false } }) });
  b.controller.start(input); await tick();
  assert.equal(b.controller.snapshot.attempt.phase, "uncertain");
  assert.equal(b.controller.snapshot.attempt.turn, null);
});

test("404 does not automatically replace the request; returning to draft is explicit", async () => {
  const { controller: c, calls } = world({ ask: () => Promise.reject(new ApiError(429,"daily_budget_exceeded")),
    turn: () => Promise.reject(new ApiError(404,"not_found")) });
  c.start(input); await tick();
  assert.equal(c.returnToDraft(), null);
  await c.checkStatus();
  assert.equal(c.snapshot.attempt.notFound, true);
  assert.deepEqual(c.returnToDraft(), input);
  assert.equal(c.snapshot.attempt, null);
  assert.equal(calls.filter(call => call[0] === "ask").length, 1);
});

test("a stale exact GET cannot replace a concurrently discovered terminal row", async () => {
  const d = deferred();
  const { controller: c } = world({ ask: () => Promise.reject(new Error("network")), turn: () => d.promise });
  c.start(input); await tick();
  const read = c.checkStatus();
  c.observeHistory([TURN]);
  d.resolve(active); await read;
  assert.equal(c.snapshot.attempt.phase, "settled");
  assert.equal(c.snapshot.attempt.turn.answer, ANSWER);
});

test("cancel is a distinct operation, does not abort delivery or fabricate a terminal status", async () => {
  const d = deferred(), stop = deferred();
  const w = world({ ask: (_ws,_cid,_body,onProgress) => { onProgress(progress); return d.promise; }, cancel: () => stop.promise });
  const c = w.controller;
  c.start(input);
  const request = c.cancel(MID);
  await c.cancel(MID);
  assert.equal(w.calls.filter(call => call[0] === "cancel").length, 1);
  assert.equal(w.calls[0][5].aborted, false);
  assert.notEqual(w.calls[0][5], w.calls[1][4]);
  assert.deepEqual(w.calls[1].slice(1,4), [WS,CID,MID]);
  stop.resolve("requested"); await request;
  assert.equal(c.snapshot.stop.phase, "requested");
  assert.equal(c.snapshot.attempt.phase, "sending");
  d.resolve(failed); await tick();
  assert.equal(c.snapshot.attempt.turn.status, "failed");
  assert.equal(c.snapshot.stop, null);
});

test("stop only targets known active work, including a turn loaded after navigation", async () => {
  const w = world();
  await w.controller.cancel(OTHER);
  assert.equal(w.calls.length, 0);
  w.controller.observeHistory([active]);
  await w.controller.cancel(MID);
  assert.equal(w.calls[0][0], "cancel");
  w.controller.observeHistory([storedFailure]);
  assert.equal(w.controller.snapshot.stop, null);
});

test("failed cancellation can retry; already-terminal acknowledgment awaits authoritative history", async () => {
  let calls = 0;
  const w = world({ cancel: () => ++calls === 1 ? Promise.reject(new ApiError(409,"stream_not_local")) : Promise.resolve("already_terminal") });
  w.controller.observeHistory([active]);
  await w.controller.cancel(MID);
  assert.equal(w.controller.snapshot.stop.phase, "error");
  await w.controller.cancel(MID);
  assert.equal(w.controller.snapshot.stop.phase, "already_terminal");
  assert.equal(w.controller.canStart(), false);
  w.controller.observeHistory([TURN]);
  assert.equal(w.controller.canStart(), true);
});

test("navigation disposes browser I/O but never calls server cancel or publishes a late result", async () => {
  const d = deferred();
  const w = world({ ask: () => d.promise });
  w.controller.start(input);
  const count = w.states.length;
  w.controller.dispose();
  assert.equal(w.calls[0][5].aborted, true);
  d.resolve(completed); await tick();
  assert.equal(w.states.length, count);
  assert.equal(w.calls.length, 1);
  assert.equal(w.refreshes(), 0);
  assert.equal(w.controller.start(input), false);
});

test("dispose aborts an in-flight status read and cancellation request without late updates", async () => {
  const read = deferred(), stop = deferred();
  const w = world({ ask: () => Promise.reject(new Error("network")), turn: () => read.promise, cancel: () => stop.promise });
  w.controller.start(input); await tick();
  const checking = w.controller.checkStatus();
  w.controller.observeHistory([active]);
  const stopping = w.controller.cancel(MID);
  const count = w.states.length;
  w.controller.dispose();
  assert.equal(w.calls.find(call => call[0] === "turn")[4].aborted, true);
  assert.equal(w.calls.find(call => call[0] === "cancel")[4].aborted, true);
  read.resolve(TURN); stop.resolve("requested"); await Promise.all([checking,stopping]);
  assert.equal(w.states.length, count);
});

test("wrong result identity and ungrounded completed draft never become a terminal UI turn", async () => {
  for (const result of [
    { ...completed, completion: { ...COMPLETED, userMessageId: OTHER } },
    { ...completed, completion: { ...COMPLETED, grounded: false } },
    { ...completed, citations: [] },
  ]) {
    const w = world({ ask: () => Promise.resolve(result) });
    w.controller.start(input); await tick();
    assert.equal(w.controller.snapshot.attempt.phase, "uncertain");
    assert.equal(w.controller.snapshot.attempt.turn, null);
  }
});

test("thread merge deduplicates active and settled turns and prefers durable terminal data", async () => {
  const w = world();
  w.controller.start(input); await tick();
  const a = w.controller.snapshot.attempt;
  assert.equal(threadItems([],a).length, 1);
  const bridged = threadItems([active],a);
  assert.equal(bridged.length, 1);
  assert.equal(bridged[0].turn.answer, ANSWER);
  assert.equal(bridged[0].attempt,a);
  const saved = threadItems([TURN],a);
  assert.equal(saved[0].turn,TURN);
  assert.equal(saved[0].attempt,a);
  const conflict = { ...TURN, question: "Different question" };
  assert.equal(threadItems([conflict],a)[0].attempt,null);
});

test("an already accepted UUID cannot be abandoned after a later unreadable status or rebound on replay", async () => {
  let calls = 0;
  const w = world({
    ask: (_ws,_cid,_body,onProgress) => {
      onProgress(++calls === 1 ? progress : { ...progress, messageId: OTHER });
      return Promise.reject(new Error("connection lost"));
    },
    turn: () => Promise.reject(new ApiError(404,"not_found")),
  });
  w.controller.start(input); await tick();
  await w.controller.checkStatus();
  assert.equal(w.controller.snapshot.attempt.acceptedMessageId, ASSISTANT);
  assert.equal(w.controller.snapshot.attempt.notFound, false);
  assert.equal(w.controller.returnToDraft(), null);
  assert.equal(w.controller.retry(), true); await tick();
  assert.equal(w.controller.snapshot.attempt.phase, "uncertain");
  assert.equal(w.controller.snapshot.attempt.acceptedMessageId, ASSISTANT);
  assert.equal(w.controller.snapshot.attempt.turn, null);
});
