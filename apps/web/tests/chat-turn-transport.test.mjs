import test from "node:test";
import assert from "node:assert/strict";
import { BrowserApi } from "../src/lib/api-client.ts";
import { ChatTurnController } from "../src/lib/chat-turn-controller.ts";
import { ANSWER, CID, MID, SESSION, TURN, WS, deferred, frames, response, sse, wire } from "./fixtures.mjs";

const input = { id: MID, content: "Refund policy?", pipeline: { topK: 5 } };
const messages = "/v1/workspaces/" + WS + "/conversations/" + CID + "/messages";
const encoder = new TextEncoder();
const tick = () => new Promise(r => setImmediate(r));

async function setup(handler) {
  const calls = [], snapshots = [];
  const api = new BrowserApi({ authLock: operation => operation(), fetch: async (path, init) => {
    if (path === "/v1/auth/login") return response(SESSION());
    calls.push({ path, init });
    return handler(path, init);
  } });
  await api.login({ email: "test@example.test", password: "test-only" });
  const changed = deferred();
  const controller = new ChatTurnController(api, WS, CID, snapshot => {
    snapshots.push(snapshot);
    if (snapshot.attempt?.phase === "settled" || snapshot.attempt?.phase === "uncertain") changed.resolve();
  });
  return { api, controller, calls, snapshots, changed };
}

test("actual browser transport stages answer and citations until clean EOF even after terminal frame", async () => {
  let stream;
  const body = new ReadableStream({ start(controller) { stream = controller; } });
  const w = await setup(() => new Response(body, { headers: { "content-type": "text/event-stream" } }));
  w.controller.start(input);
  stream.enqueue(encoder.encode(wire(frames())));
  await tick();
  assert.equal(w.controller.snapshot.attempt.phase, "sending");
  assert.equal(w.controller.snapshot.attempt.turn, null);
  assert.equal(w.controller.snapshot.attempt.progress.steps.at(-1).node, "finalize");
  assert.equal(w.snapshots.some(s => JSON.stringify(s).includes(ANSWER)), false);
  stream.close(); await w.changed.promise;
  assert.equal(w.controller.snapshot.attempt.turn.answer, ANSWER);
  assert.equal(w.calls.length, 1);
  assert.equal(w.calls[0].path, messages);
});

test("actual transport rejects truncation, recovery reads exact persisted message without new POST", async () => {
  const w = await setup((path, init) => {
    if (init.method === "POST") return sse(frames().slice(0,-1));
    assert.equal(path, messages + "/" + MID);
    return response(TURN);
  });
  w.controller.start(input); await w.changed.promise;
  assert.equal(w.controller.snapshot.attempt.phase, "uncertain");
  assert.equal(w.controller.snapshot.attempt.turn, null);
  await w.controller.checkStatus();
  assert.deepEqual(w.controller.snapshot.attempt.turn, TURN);
  assert.deepEqual(w.calls.map(c => c.init.method), ["POST","GET"]);
});

test("real transport retry is an explicit identical POST and accepts a durable replay", async () => {
  let posts = 0;
  const w = await setup(() => ++posts === 1 ? sse(frames().slice(0,-1)) : sse(frames(true)));
  w.controller.start(input); await w.changed.promise;
  assert.equal(w.calls.length, 1);
  assert.equal(w.controller.retry(), true);
  await tick();
  assert.equal(w.controller.snapshot.attempt.turn.answer, ANSWER);
  assert.equal(w.controller.snapshot.attempt.progress.replayed, true);
  assert.equal(w.calls[0].init.body, w.calls[1].init.body);
  assert.equal(w.calls[0].path, w.calls[1].path);
});

test("actual transport explicit cancel uses user message ID and does not disconnect the SSE reader", async () => {
  let stream;
  const body = new ReadableStream({ start(c) { stream = c; } });
  const w = await setup((path, init) => {
    if (path.endsWith("/cancel")) return response({ status: "requested" },202);
    return new Response(body,{ headers: { "content-type": "text/event-stream" } });
  });
  w.controller.start(input);
  stream.enqueue(encoder.encode(wire(frames().slice(0,2))));
  await tick();
  await w.controller.cancel(MID);
  assert.equal(w.calls[1].path, messages + "/" + MID + "/cancel");
  assert.equal(w.controller.snapshot.stop.phase, "requested");
  assert.equal(w.calls[0].init.signal.aborted, false);
  stream.close(); await w.changed.promise;
  assert.equal(w.controller.snapshot.attempt.phase, "uncertain", "acknowledgment is not finalization");
});
