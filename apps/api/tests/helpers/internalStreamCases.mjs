/** Shared internal protocol cases for the default Vitest and native Node runners. */
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { MAX_SSE_FRAME_BYTES, MAX_SSE_STREAM_BYTES, SseDecoder, SseProtocolError } from "../../src/lib/sse.ts";
import { InternalEventValidator, InternalProtocolError, queryRunIdFor } from "../../src/integrations/internalEvents.ts";
import { AiUpstreamError, createAiClient } from "../../src/integrations/aiClient.ts";

const ctx = { workspaceId: randomUUID(), userId: randomUUID(), requestId: randomUUID() };
const run = queryRunIdFor(ctx.workspaceId, ctx.requestId);
const request = {
  question: "Refund कब मिलेगा? 🚀", conversation: [], index_config_id: randomUUID(),
  pipeline_config: { top_k: 3 },
};
const citation = {
  ordinal: 1, chunkId: randomUUID(), documentId: randomUUID(), filename: "policy-🚀.txt",
  pageStart: null, pageEnd: null, snippet: "Refund within thirty days.", score: 0.81,
};
const result = {
  runId: run, answer: "Refund within thirty days [1]. 🚀", refused: false,
  refusalReason: null, grounded: true, regenerations: 0, truncated: false,
  route: "in_scope", latencyMs: 42, citations: [citation],
};

function frame(id, name, value) {
  return Buffer.from(`id: ${id}\nevent: ${name}\ndata: ${JSON.stringify(value)}\n\n`);
}
function sequence(final = result, nodes = ["classify", "rewrite", "retrieve", "grade", "evidence", "generate", "verify", "finalize"]) {
  const all = [frame(1, "run.started", { runId: run, cache: "none" })];
  for (const node of nodes) {
    all.push(frame(all.length + 1, "step.started", { node }));
    all.push(frame(all.length + 1, "step.completed", { node, durationMs: 1, summary: {} }));
  }
  all.push(frame(all.length + 1, "final", final));
  return all;
}
function parse(chunks, expected = run) {
  const decoder = new SseDecoder();
  const validator = new InternalEventValidator(expected);
  const events = [];
  for (const chunk of chunks) {
    for (const wire of decoder.push(chunk)) {
      const event = validator.accept(wire);
      if (event) events.push(event);
    }
  }
  decoder.finish();
  validator.finish();
  return events;
}

export function registerInternalStreamTests(test) {
  test("UUIDv5 matches Python's known vector", () => {
    assert.equal(queryRunIdFor("aabbccdd-1122-4333-8444-aabbccddeeff",
      "12223333-4444-4555-8666-778899000011"), "fad088e0-0213-594a-b560-2e01be1bec24");
    assert.throws(() => queryRunIdFor("invalid", ctx.requestId), InternalProtocolError);
  });

  test("fragmented UTF-8 byte-by-byte, comments and coalesced frames", () => {
    const list = sequence();
    list.splice(1, 0, Buffer.from(": keep-alive\n\n"));
    const raw = Buffer.concat(list);
    const bytes = Array.from(raw, n => Uint8Array.of(n));
    const events = parse(bytes);
    assert.equal(events[0].name, "run.started");
    assert.deepEqual(events.at(-1).data, result);
    assert.deepEqual(parse([raw]), events);
  });

  test("CRLF boundaries and randomized fragmentation", () => {
    const wire = Buffer.from(Buffer.concat(sequence()).toString().replaceAll("\n", "\r\n"));
    let seed = 123;
    for (let runIndex = 0; runIndex < 40; runIndex++) {
      const chunks = [];
      for (let pos = 0; pos < wire.length;) {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        const end = Math.min(wire.length, pos + 1 + (seed % 71));
        chunks.push(wire.subarray(pos, end));
        pos = end;
      }
      assert.deepEqual(parse(chunks).at(-1).data, result);
    }
  });

  test("strict SSE dialect rejects extra, missing, duplicate fields and noncanonical ids", () => {
    for (const invalid of [
      "event: final\ndata: {}\n\n", "id: 1\nid: 1\nevent: final\ndata: {}\n\n",
      "id: 01\nevent: final\ndata: {}\n\n", "id: 1\nevent: final\ndata: {}\ndata: {}\n\n",
      "retry: 1000\n\n", ": unexpected\n\n", "\n", "id: 1\revent: final\rdata: {}\r\r",
      "\ufeffid: 1\nevent: final\ndata: {}\n\n", "id: 1\nevent: final\ndata: {}\n\ntruncated",
    ]) {
      assert.throws(() => {
        const decoder = new SseDecoder();
        [...decoder.push(Buffer.from(invalid))];
        decoder.finish();
      }, SseProtocolError, invalid);
    }
  });

  test("truncated or malformed UTF-8 fails rather than replacement-character decoding", () => {
    const decoder = new SseDecoder();
    assert.throws(() => [...decoder.push(Buffer.concat([
      Buffer.from("id: 1\nevent: final\ndata: \""), Buffer.from([0xf0, 0x9f]), Buffer.from("\"\n\n"),
    ]))], SseProtocolError);
    const partial = new SseDecoder();
    [...partial.push(Buffer.from("id: 1\nevent: final\ndata: {}\n"))];
    assert.throws(() => partial.finish(), SseProtocolError);
  });

  test("frame and total byte bounds", () => {
    assert.throws(() => [...new SseDecoder().push(new Uint8Array(MAX_SSE_FRAME_BYTES + 1))], SseProtocolError);
    assert.throws(() => [...new SseDecoder().push(new Uint8Array(MAX_SSE_STREAM_BYTES + 1))], SseProtocolError);
    const decoder = new SseDecoder();
    [...decoder.push(new Uint8Array(MAX_SSE_FRAME_BYTES))];
    assert.throws(() => [...decoder.push(Uint8Array.of(1))], SseProtocolError);
  });

  test("first run ID and strictly increasing sequence are bound", () => {
    assert.throws(() => parse(sequence(), randomUUID()), InternalProtocolError);
    const early = new InternalEventValidator(run);
    assert.throws(() => early.accept({
      kind: "event", id: 1, name: "run.started",
      data: JSON.stringify({ runId: randomUUID(), cache: "none" }),
    }), InternalProtocolError);
    const all = sequence();
    all[1] = frame(4, "step.started", { node: "classify" });
    assert.throws(() => parse(all), InternalProtocolError);
    assert.throws(() => parse([frame(1, "error", { code: "internal_error", message: "" })]), InternalProtocolError);
  });

  test("JSON duplicate keys, escaped duplicate, unknown nested fields and deep nesting", () => {
    for (const raw of [
      `{"runId":"${run}","cache":"exact","cache":"none"}`,
      `{"runId":"${run}","cache":"exact","\\u0063ache":"none"}`,
      `{"runId":"${run}","cache":"none","unexpected":null}`,
      `{"runId":"${run}","cache":"none","__proto__":{}}`,
      "[".repeat(17) + "0" + "]".repeat(17),
    ]) {
      const v = new InternalEventValidator(run);
      assert.throws(() => v.accept({ kind: "event", id: 1, name: "run.started", data: raw }), InternalProtocolError);
    }
    const changed = { ...result, citations: [{ ...citation, extra: true }] };
    assert.throws(() => parse(sequence(changed)), InternalProtocolError);
  });

  test("invalid citation markers, duplicate ordinals, incorrect metadata and nonfinite scores", () => {
    for (const value of [
      { ...result, answer: "No citation." },
      { ...result, answer: "Claim [01]." },
      { ...result, answer: "Claim [1] and [2]." },
      { ...result, citations: [citation, citation] },
      { ...result, citations: [{ ...citation, pageStart: 9, pageEnd: 8 }] },
      { ...result, citations: [{ ...citation, score: null }] },
      { ...result, citations: [{ ...citation, chunkId: "not-uuid" }] },
    ]) assert.throws(() => parse(sequence(value)), InternalProtocolError);

    const frames = sequence();
    frames[frames.length - 1] = Buffer.from(frames.at(-1).toString().replace('"score":0.81', '"score":1e999'));
    assert.throws(() => parse(frames), InternalProtocolError);
  });

  test("Unicode limits use code points and reject lone surrogates and NUL", () => {
    const expanded = { ...result, citations: [{ ...citation, filename: "🚀".repeat(255) }] };
    assert.equal(parse(sequence(expanded)).at(-1).data.citations[0].filename, expanded.citations[0].filename);
    for (const filename of ["🚀".repeat(256), "a\ud800", "a\u0000"]) {
      assert.throws(() => parse(sequence({ ...result, citations: [{ ...citation, filename }] })), InternalProtocolError);
    }
  });

  test("in-scope success requires grounding and generation/verification steps", () => {
    for (const final of [{ ...result, grounded: false }, { ...result, grounded: null },
      { ...result, runId: randomUUID() }, { ...result, regenerations: 1 }]) {
      assert.throws(() => parse(sequence(final)), InternalProtocolError);
    }
    assert.throws(() => parse(sequence(result, ["classify", "generate", "finalize"])), InternalProtocolError);
    assert.throws(() => parse(sequence(result, ["classify", "generate", "verify"])), InternalProtocolError);
    const regenerated = { ...result, regenerations: 1 };
    assert.equal(parse(sequence(regenerated, ["classify", "generate", "verify", "generate", "verify", "finalize"]))
      .at(-1).data.regenerations, 1);
  });

  test("only the designated canned chitchat and explicit refusals bypass grounding", () => {
    const canned = {
      ...result, answer: "Hello! I answer questions using the documents in your workspace. Ask me something about them.",
      grounded: null, route: "chitchat", citations: [],
    };
    const refusal = { ...result, answer: "I could not verify an answer.", grounded: false, refused: true,
      refusalReason: "ungrounded", citations: [] };
    assert.deepEqual(parse(sequence(canned, ["classify", "finalize"])).at(-1).data, canned);
    assert.deepEqual(parse(sequence(refusal)).at(-1).data, refusal);
    for (const bad of [
      { ...canned, answer: "Generated unverified claim" },
      { ...refusal, grounded: true }, { ...refusal, refused: false },
      { ...refusal, refusalReason: "no_evidence" }, { ...refusal, truncated: true },
    ]) assert.throws(() => parse(sequence(bad)), InternalProtocolError);
  });

  test("unverified token, incorrect step pairing, unknown event, duplicate terminal rejected", () => {
    for (const f of [
      frame(2, "token", { text: "secret" }),
      frame(2, "step.completed", { node: "verify", durationMs: 1, summary: {} }),
      frame(2, "unknown", {}),
    ]) assert.throws(() => parse([sequence()[0], f]), InternalProtocolError);
    const all = sequence();
    assert.throws(() => parse([...all, all.at(-1)]), InternalProtocolError);
    assert.throws(() => parse([...all, Buffer.from(": keep-alive\n\n")]), InternalProtocolError);
  });

  test("error code is validated and upstream error prose never forwarded", () => {
    const first = sequence()[0];
    const error = frame(2, "error", { code: "llm_timeout", message: "PRIVATE PROVIDER BODY" });
    assert.deepEqual(parse([first, error]).at(-1), {
      name: "error", data: { code: "llm_timeout", message: "The answer could not be completed." },
    });
    assert.throws(() => parse([first, frame(2, "error", { code: "private_text", message: "secret" })]), InternalProtocolError);
  });

  const signedBytes = Buffer.from(JSON.stringify(request));
  const sign = async () => ({ body: signedBytes, token: "dummy-test-token" });
  const origin = "http://127.0.0.1:8000";
  const defaults = { serviceUrl: origin, sign, connectTimeoutMs: 1000, idleTimeoutMs: 500, totalTimeoutMs: 2000 };
  function client(fetchImpl, config = {}) {
    return createAiClient({ ...defaults, ...config }, fetchImpl);
  }
  function response(body = Buffer.concat(sequence()), options = {}) {
    return new Response(body, { headers: { "Content-Type": "text/event-stream; charset=utf-8" }, ...options });
  }
  async function collect(stream) {
    const events = [];
    for await (const event of stream.events) events.push(event);
    return events;
  }
  const isError = kind => error => error instanceof AiUpstreamError && error.kind === kind &&
    error.message === "Internal answer service call failed.";
  const signal = () => new AbortController().signal;

  // Production timers are deliberately unref'ed. Keep the test runner alive
  // when testing a mocked I/O promise that has no operating system handles.
  async function watchdog(promise) {
    let timer;
    try {
      return await Promise.race([promise, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("Test did not complete")), 2000);
      })]);
    } finally {
      clearTimeout(timer);
    }
  }

  test("client sends exact signed bytes and requires redirect:error, then re-encodes events", async () => {
    let sent;
    const stream = await client(async (url, init) => {
      sent = init;
      assert.equal(url, origin + "/internal/v1/query/stream");
      assert.deepEqual(Buffer.from(init.body), signedBytes);
      assert.equal(init.headers.Authorization, "Bearer dummy-test-token");
      assert.equal(init.headers.Accept, "text/event-stream");
      assert.equal(init.redirect, "error");
      return response();
    }).open(request, ctx, signal());
    const all = await collect(stream);
    assert.deepEqual(all.at(-1).data, result);
    assert.equal(sent.signal.aborted, true);
    stream.close();
  });

  test("client refuses unsafe URL configuration and inconsistent deadlines", () => {
    for (const serviceUrl of ["file:///tmp/x", "javascript:alert(1)", "http://user:pass@host",
      "http://host/path", "http://host/?token=x", "http://host/#fragment", "bad"]) {
      assert.throws(() => client(fetch, { serviceUrl }), /Invalid AI service URL/);
    }
    assert.throws(() => client(fetch, { totalTimeoutMs: 10 }), /Invalid AI client/);
  });

  test("non-200 status is typed; provider body is cancelled and never read", async () => {
    for (const [status, kind] of [[401, "rejected"], [404, "invalid"], [409, "conflict"],
      [422, "invalid"], [429, "unavailable"], [503, "unavailable"], [504, "timeout"], [500, "bad_gateway"]]) {
      let cancelled = false;
      const stream = new ReadableStream({ cancel() { cancelled = true; } });
      const c = client(async () => new Response(stream, { status, headers: { "Retry-After": "2" } }));
      await assert.rejects(c.open(request, ctx, signal()), err => {
        assert.ok(isError(kind)(err));
        assert.equal(err.status, status);
        if (status === 429 || status === 503) assert.equal(err.retryAfterSeconds, 2);
        return true;
      });
      assert.equal(cancelled, true);
    }
  });

  test("HTTP 200 wrong content-type, compression and missing body fail closed", async () => {
    for (const r of [
      response("not SSE", { headers: { "Content-Type": "text/html" } }),
      response("compressed", { headers: { "Content-Type": "text/event-stream", "Content-Encoding": "gzip" } }),
      response(null),
    ]) await assert.rejects(client(async () => r).open(request, ctx, signal()), isError("bad_gateway"));
  });

  test("fetch failure is redacted and never retried", async () => {
    let calls = 0;
    const c = client(async () => { calls++; throw new Error("SECRET_URL_KEY"); });
    await assert.rejects(c.open(request, ctx, signal()), isError("unavailable"));
    assert.equal(calls, 1);
  });

  test("missing terminal is truncated; invalid frame, duplicate terminal and trailing bytes are protocol errors", async () => {
    const all = sequence();
    const cases = [
      [Buffer.concat(all.slice(0, -1)), "truncated"],
      [Buffer.concat([...all, all.at(-1)]), "protocol"],
      [Buffer.concat([...all, Buffer.from("partial")]), "protocol"],
      [Buffer.concat([all[0], frame(2, "token", { text: "UNVERIFIED" })]), "protocol"],
    ];
    for (const [body, kind] of cases) {
      const s = await client(async () => response(body)).open(request, ctx, signal());
      const exposed = [];
      await assert.rejects(async () => {
        for await (const event of s.events) exposed.push(event);
      }, isError(kind));
      assert.ok(!exposed.some(e => e.name === "final" || e.name === "token"));
    }
  });

  test("terminal withheld until clean EOF", async () => {
    let source;
    const wire = new ReadableStream({ start(controller) { source = controller; controller.enqueue(Buffer.concat(sequence())); } });
    const s = await client(async () => response(wire)).open(request, ctx, signal());
    const iterator = s.events[Symbol.asyncIterator]();
    for (let i = 0; i < sequence().length - 1; i++) assert.notEqual((await iterator.next()).value.name, "final");
    let resolved = false;
    const pending = iterator.next().then(value => { resolved = true; return value; });
    await delay(20);
    assert.equal(resolved, false);
    source.close();
    assert.equal((await pending).value.name, "final");
    assert.equal((await iterator.next()).done, true);
  });

  test("explicit parent abort before opening and during blocked read", async () => {
    const parent = new AbortController();
    parent.abort();
    let calls = 0;
    const never = client(async () => { calls++; return response(); });
    await assert.rejects(never.open(request, ctx, parent.signal), isError("aborted"));
    assert.equal(calls, 0);
    const active = new AbortController();
    let cancelled = false;
    const wire = new ReadableStream({
      start(ctrl) { ctrl.enqueue(sequence()[0]); },
      cancel() { cancelled = true; },
    });
    const s = await client(async () => response(wire)).open(request, ctx, active.signal);
    const it = s.events[Symbol.asyncIterator]();
    assert.equal((await it.next()).value.name, "run.started");
    const pending = it.next();
    active.abort();
    await assert.rejects(pending, isError("aborted"));
    assert.equal(cancelled, true);
  });

  test("close without consuming or early iterator return releases the upstream", async () => {
    for (const consume of [false, true]) {
      let cancelled = false;
      const wire = new ReadableStream({
        start(ctrl) { ctrl.enqueue(sequence()[0]); },
        cancel() { cancelled = true; },
      });
      const s = await client(async () => response(wire)).open(request, ctx, signal());
      if (consume) {
        const it = s.events[Symbol.asyncIterator]();
        await it.next();
        await it.return();
      } else s.close();
      s.close();
      assert.equal(cancelled, true);
      assert.throws(() => s.events[Symbol.asyncIterator](), isError("aborted"));
    }
  });

  test("header deadline bounds noncooperative fetch and cancels late response", async () => {
    let resolveFetch;
    let cancelled = false;
    const c = client(() => new Promise(resolve => { resolveFetch = resolve; }),
      { connectTimeoutMs: 20, idleTimeoutMs: 100, totalTimeoutMs: 500 });
    await watchdog(assert.rejects(c.open(request, ctx, signal()), isError("timeout")));
    resolveFetch(response(new ReadableStream({ cancel() { cancelled = true; } })));
    await delay(10);
    assert.equal(cancelled, true);
  });

  test("idle deadline bounds a silent upstream", async () => {
    const wire = new ReadableStream();
    const s = await client(async () => response(wire), { connectTimeoutMs: 100, idleTimeoutMs: 20, totalTimeoutMs: 500 })
      .open(request, ctx, signal());
    await watchdog(assert.rejects(collect(s), isError("timeout")));
  });

  test("total deadline still runs during downstream backpressure", async () => {
    let cancelled = false;
    const wire = new ReadableStream({ start(ctrl) { ctrl.enqueue(sequence()[0]); }, cancel() { cancelled = true; } });
    const s = await client(async () => response(wire), { connectTimeoutMs: 50, idleTimeoutMs: 50, totalTimeoutMs: 70 })
      .open(request, ctx, signal());
    const iterator = s.events[Symbol.asyncIterator]();
    assert.equal((await iterator.next()).value.name, "run.started");
    await delay(100);
    assert.equal(cancelled, true);
    await assert.rejects(iterator.next(), isError("timeout"));
  });

}
