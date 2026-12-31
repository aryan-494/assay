import assert from "node:assert/strict";
import { test } from "node:test";
import { answerParts, parseChatEvent, parseTurn, CHITCHAT } from "../src/lib/chat-contract.ts";
import { ChatStream, readChatStream } from "../src/lib/chat-stream.ts";
import { SseDecoder } from "../src/lib/sse-frames.ts";
import { ACCEPTED, ANSWER, CITE, COMPLETED, META, MID, OTHER, PROBLEM, TURN, frames, sse, wire, deferred } from "./fixtures.mjs";

test("fragmented UTF-8, step progress, answer withheld until clean EOF", async () => {
  const bytes = new TextEncoder().encode(wire(frames()));
  let controller;
  const stream = new ReadableStream({ start(c) { controller = c; } });
  const progress = [];
  let completed = false;
  const pending = readChatStream(new Response(stream, { headers: { "Content-Type": "text/event-stream" } }), MID,
    state => progress.push(state)).then(value => { completed = true; return value; });
  for (let i = 0; i < bytes.length; i++) controller.enqueue(bytes.subarray(i, i + 1));
  await new Promise(resolve => setTimeout(resolve, 10));
  assert.equal(completed, false);
  assert.ok(progress.length > 0);
  assert.equal(progress.some(p => "answer" in p || "citations" in p), false);
  assert.equal(progress.at(-1).steps.at(-1).node, "finalize");
  controller.close();
  const result = await pending;
  assert.equal(result.kind, "completed");
  assert.equal(result.answer, ANSWER);
  assert.deepEqual(result.citations, [CITE]);
});
test("terminal replay is accepted without a fabricated run or step", async () => {
  const result = await readChatStream(sse(frames(true)), MID);
  assert.equal(result.completion.replayed, true);
  assert.equal(result.answer, ANSWER);
});
test("safe failure after admission and interrupted step", async () => {
  const f = frames().slice(0, 3);
  f.push(["error", PROBLEM]);
  assert.deepEqual(await readChatStream(sse(f), MID), { kind: "failed", problem: {
    code: PROBLEM.code, messageId: PROBLEM.messageId, userMessageId: MID,
    detail: PROBLEM.detail, status: PROBLEM.status, recorded: true,
  } });
});
test("failed replay does not require a fresh run", async () => {
  assert.equal((await readChatStream(sse([["message.accepted", { ...ACCEPTED, replayed: true }], ["error", PROBLEM]]), MID)).kind, "failed");
});
test("refusal and exact chitchat exception contain no citations", async () => {
  const f = frames(true);
  f[1][1].text = "Not enough evidence.";
  f[2][1] = [];
  Object.assign(f[3][1], { status: "refused", grounded: false, refusalReason: "ungrounded" });
  assert.equal((await readChatStream(sse(f), MID)).completion.status, "refused");
  f[1][1].text = CHITCHAT;
  Object.assign(f[3][1], { status: "complete", route: "chitchat", grounded: null, refusalReason: null });
  assert.equal((await readChatStream(sse(f), MID)).answer, CHITCHAT);
});
test("token and citations cannot be observed through progress snapshots", () => {
  const m = new ChatStream(MID), decoder = new SseDecoder();
  for (const frame of decoder.push(new TextEncoder().encode(wire(frames())))) {
    m.accept(frame);
    const snapshot = m.progress();
    assert.equal("answer" in snapshot, false);
    snapshot.steps.length = 0;
  }
  assert.equal(m.progress().steps.length, 2);
  assert.equal(m.finish().answer, ANSWER);
});
test("duplicate, missing and foreign event identities are rejected", async () => {
  for (const mutate of [
    f => { f[0][1] = { ...ACCEPTED, userMessageId: OTHER }; },
    f => { f[0][1] = { ...ACCEPTED, messageId: MID }; },
    f => { f.at(-1)[1] = { ...COMPLETED, runId: OTHER }; },
    f => { f.at(-1)[1] = { ...COMPLETED, messageId: OTHER }; },
    f => { f.at(-1)[1] = { ...COMPLETED, replayed: true }; },
    f => { f.splice(1, 1); },
    f => { f.push(["message.completed", COMPLETED]); },
  ]) { const f = frames(); mutate(f); await assert.rejects(readChatStream(sse(f), MID)); }
});
test("wrong step pairing, premature token, and invalid terminal order are rejected", async () => {
  for (const mutate of [
    f => { f[3][1].node = "retrieve"; },
    f => { f.splice(4, 2); },
    f => { [f[6], f[7]] = [f[7], f[6]]; },
    f => { f.splice(7, 0, ["token", { text: "another" }]); },
    f => { f.splice(1, 0, ["unknown", {}]); },
  ]) { const f = frames(); mutate(f); await assert.rejects(readChatStream(sse(f), MID)); }
});
test("unverified answers and missing, extra or duplicated citations fail closed", async () => {
  for (const mutate of [
    f => { f.at(-1)[1].grounded = false; },
    f => { f.at(-1)[1].grounded = null; },
    f => { f.at(-2)[1] = []; },
    f => { f.at(-2)[1] = [CITE, CITE]; },
    f => { f.at(-2)[1] = [{ ...CITE, ordinal: 2 }]; },
    f => { f.at(-3)[1].text = "No marker"; },
    f => { f.at(-3)[1].text = "Invalid [01]"; },
  ]) { const f = frames(); mutate(f); await assert.rejects(readChatStream(sse(f), MID)); }
});
test("truncation, wrong content type, missing body and event after terminal", async () => {
  const valid = wire(frames());
  for (const text of [valid.slice(0, -1), wire(frames().slice(0, -1)), valid + ": keep-alive\n\n", valid.replace("id: 2", "id: 7")]) {
    await assert.rejects(readChatStream(new Response(text, { headers: { "Content-Type": "text/event-stream" } }), MID));
  }
  await assert.rejects(readChatStream(new Response(valid), MID));
  await assert.rejects(readChatStream(new Response(null, { headers: { "Content-Type": "text/event-stream" } }), MID));
});
test("PROTOCOL failure cancels the reader, not a new request", async () => {
  const cancelled = deferred();
  const stream = new ReadableStream({
    start(c) { c.enqueue(new TextEncoder().encode("id: 1\nevent: invalid\ndata: {}\n\n")); },
    cancel() { cancelled.resolve(); },
  });
  await assert.rejects(readChatStream(new Response(stream, { headers: { "Content-Type": "text/event-stream" } }), MID));
  await cancelled.promise;
});
test("citation chips preserve original text, repeated markers, and unknown markers safely", () => {
  const text = "<img onerror=alert(1)> [1] then [9] [1].";
  assert.deepEqual(answerParts(text, [CITE]), [
    { kind: "text", text: "<img onerror=alert(1)> " }, { kind: "citation", ordinal: 1 },
    { kind: "text", text: " then [9] " }, { kind: "citation", ordinal: 1 }, { kind: "text", text: "." },
  ]);
  assert.deepEqual(answerParts("No evidence.", []), [{ kind: "text", text: "No evidence." }]);
});
test("durable history supports snapshots after source deletion, rejects provisional text", () => {
  assert.deepEqual(parseTurn({ ...TURN, citations: [{ ...CITE, chunkId: null, documentId: null, score: null }] }).citations[0].documentId, null);
  assert.equal(parseTurn({ ...TURN, final: null, citations: [], status: "streaming", answer: "" }).status, "streaming");
  assert.throws(() => parseTurn({ ...TURN, final: null, citations: [], status: "streaming" }));
  assert.throws(() => parseTurn({ ...TURN, final: { ...META, grounded: false } }));
});
test("strict JSON fields, number ranges and unsafe strings are rejected", () => {
  for (const bad of [{ ...ACCEPTED, extra: true }, { ...ACCEPTED, replayed: "false" }])
    assert.throws(() => parseChatEvent("message.accepted", JSON.stringify(bad)));
  assert.throws(() => parseChatEvent("token", JSON.stringify({ text: "\u0000" })));
  assert.throws(() => parseChatEvent("token", JSON.stringify({ text: "\ud800" })));
  assert.throws(() => parseChatEvent("citations", JSON.stringify([{ ...CITE, ordinal: 21 }])));
  assert.throws(() => parseChatEvent("message.completed", JSON.stringify({ ...COMPLETED, costUsd: -1 })));
});

test("wire compatibility with the actual API SSE encoder", async () => {
  const { encodePublicFrame } = await import("../../api/src/modules/chat/chat.channel.ts");
  const bytes = frames().map(([name, data], i) => encodePublicFrame(i + 1, name, data)).join("");
  const result = await readChatStream(new Response(bytes, { headers: { "Content-Type": "text/event-stream" } }), MID);
  assert.equal(result.answer, ANSWER);
  assert.equal(result.completion.runId, COMPLETED.runId);
});
test("duplicate decoded JSON keys and excessive nesting fail closed", () => {
  const data = JSON.stringify(ACCEPTED).slice(0, -1) + ',"replay\\u0065d":true}';
  assert.throws(() => parseChatEvent("message.accepted", data));
  assert.throws(() => parseChatEvent("step.completed", '{"node":"classify","durationMs":1,"summary":' + "[".repeat(20) + "0" + "]".repeat(20) + "}"));
});
