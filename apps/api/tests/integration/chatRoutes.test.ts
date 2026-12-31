/** Real Express + real PostgreSQL + a scripted private HTTP/SSE peer.
 * No Gemini, real secrets or external network. The peer independently checks
 * the cross-service JWT and persists the run before emitting its final frame.
 */
import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import pathUtil from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { sql } from "drizzle-orm";
import { jwtVerify } from "jose";
import pino from "pino";
import { afterAll, beforeAll, expect, it } from "vitest";
import { loadOptionalChatConfig } from "../../src/config/chat";
import { UPLOAD_ENV_KEYS } from "../../src/config/uploads";
import { closeDb, db } from "../../src/db/client";
import { withTenant } from "../../src/db/withTenant";
import { queryRunIdFor, type InternalCitation, type InternalFinal } from "../../src/integrations/internalEvents";
import type { AiQueryRequest } from "../../src/integrations/internalQuery";
import { SseDecoder } from "../../src/lib/sse";
import { createChatRuntime, type ChatRuntime } from "../../src/modules/chat/chat.runtime";
import { bearer, cleanupTestData, makeApp, registerUser, TEST_SECRET, type TestApp, type TestUser } from "../helpers/testApp";

const SERVICE_SECRET = "scripted-private-service-test-key-123456789";
const key = new TextEncoder().encode(SERVICE_SECRET);
const workspace = randomUUID(), recipe = randomUUID();
const source = "Refunds are issued within 14 days.";
const answer = "Refunds are issued within 14 days [1].";
const hash = (s: string | Buffer) => createHash("sha256").update(s).digest();
const prefix = "/v1/workspaces/" + workspace + "/conversations";
const seen: { wid: string; uid: string; rid: string; runId: string; body: AiQueryRequest }[] = [];
const tasks = new Set<Promise<void>>();
const gates = new Map<string, { wait: Promise<void>; release: () => void }>();
let app: TestApp, runtime: ChatRuntime, ai: Server, api: Server, apiUrl: string, aiUrl: string;
let owner: TestUser, member: TestUser, viewer: TestUser, outsider: TestUser;
let citation: InternalCitation;
let healthy = true;

function gate(question: string) {
  let release!: () => void;
  const wait = new Promise<void>(resolve => { release = resolve; });
  gates.set(question, { wait, release });
  return release;
}
async function listen(server: Server) {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return "http://127.0.0.1:" + (server.address() as AddressInfo).port;
}
async function close(server: Server | undefined) {
  if (!server?.listening) return;
  const ended = once(server, "close");
  server.close();
  server.closeAllConnections();
  await ended;
}

async function privatePeer(req: IncomingMessage, res: ServerResponse) {
  if (req.method === "GET" && req.url === "/healthz") {
    expect(req.headers.authorization).toBeUndefined();
    res.writeHead(healthy ? 200 : 503).end();
    return;
  }
  expect(req.method).toBe("POST");
  expect(req.url).toBe("/internal/v1/query/stream");
  const chunks: Buffer[] = [];
  for await (const part of req) chunks.push(Buffer.from(part));
  const bytes = Buffer.concat(chunks);
  const auth = req.headers.authorization;
  expect(auth).toMatch(/^Bearer /);
  const { payload } = await jwtVerify(auth!.slice(7), key, {
    issuer: "assay-api", audience: "assay-ai", algorithms: ["HS256"],
    requiredClaims: ["wid", "uid", "rid", "bh", "iat", "exp"],
  });
  expect(payload.bh).toBe(hash(bytes).toString("hex"));
  expect(payload.wid).toBe(workspace);
  expect([owner.id, member.id]).toContain(payload.uid);
  const wid = String(payload.wid), uid = String(payload.uid), rid = String(payload.rid);
  const body = JSON.parse(bytes.toString("utf8")) as AiQueryRequest;
  expect(Object.keys(body).sort()).toEqual(["conversation", "index_config_id", "pipeline_config", "question"]);
  expect(body.index_config_id).toBe(recipe);
  const runId = queryRunIdFor(wid, rid);
  const pipeline = { request_id: rid, top_k: body.pipeline_config.top_k, verify: { max_regenerations: 1 } };
  await withTenant(wid, tx => tx.execute(sql`
    INSERT INTO query_runs (id, workspace_id, source, index_config_id, pipeline_config, question)
    VALUES (${runId}, ${wid}, 'chat', ${recipe}, ${JSON.stringify(pipeline)}::jsonb, ${body.question})
  `));
  seen.push({ wid, uid, rid, runId, body });

  const disconnected = new Promise<void>(resolve => {
    if (res.destroyed) resolve();
    else res.once("close", resolve);
  });
  let seq = 0;
  const emit = (name: string, data: unknown) => res.write("id: " + (++seq) + "\nevent: " + name + "\ndata: " + JSON.stringify(data) + "\n\n");
  res.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8" });
  emit("run.started", { runId, cache: "none" });
  if (gates.has(body.question)) await Promise.race([gates.get(body.question)!.wait, disconnected]);
  if (res.destroyed) {
    await withTenant(wid, tx => tx.execute(sql`
      UPDATE query_runs SET status='failed', error='cancelled', finished_at=now() WHERE id=${runId} AND status='running'
    `));
    return;
  }

  const result: InternalFinal = {
    runId, answer, refused: false, refusalReason: null, grounded: true, regenerations: 0,
    truncated: false, route: "in_scope", latencyMs: 123, citations: [citation],
  };
  for (const node of ["classify", "rewrite", "retrieve", "grade", "generate", "verify", "finalize"]) {
    emit("step.started", { node });
    emit("step.completed", { node, durationMs: 1, summary: {} });
  }
  await withTenant(wid, async tx => {
    await tx.execute(sql`
      UPDATE query_runs SET status='succeeded', answer=${result.answer}, refused=false,
        grounded=true, regenerations=0, latency_ms=123, cost_usd=0.00125, finished_at=now(),
        pipeline_config=pipeline_config || '{"agent":{"route":"in_scope"},"grounded_status":"verified"}'::jsonb
      WHERE id=${runId}
    `);
    await tx.execute(sql`INSERT INTO llm_calls (workspace_id, run_id, purpose, provider, model, price_known)
      VALUES (${wid}, ${runId}, 'classify', 'scripted', 'test', false)`);
  });
  emit("final", body.question === "Forged final" ? { ...result, answer: "Fabricated refund policy [1]." } : result);
  res.end();
}

beforeAll(async () => {
  ai = createServer((req, res) => {
    const task = privatePeer(req, res).catch(() => {
      if (!res.headersSent) res.writeHead(500).end();
      else res.destroy();
    });
    tasks.add(task);
    void task.finally(() => tasks.delete(task));
  });
  aiUrl = await listen(ai);
  const cfg = loadOptionalChatConfig(TEST_SECRET, {
    AI_SERVICE_URL: aiUrl, INTERNAL_JWT_SECRET: SERVICE_SECRET,
    AI_CONNECT_TIMEOUT_MS: "5000", AI_STREAM_IDLE_TIMEOUT_MS: "10000", AI_TOTAL_TIMEOUT_MS: "15000",
  })!;
  runtime = createChatRuntime(cfg, TEST_SECRET, pino({ level: "silent" }));
  app = makeApp({}, { chat: runtime });
  owner = await registerUser(app, "chat-route-owner");
  member = await registerUser(app, "chat-route-member");
  viewer = await registerUser(app, "chat-route-viewer");
  outsider = await registerUser(app, "chat-route-outsider");
  await db.execute(sql`INSERT INTO workspaces (id, name, slug, created_by)
    VALUES (${workspace}, 'HTTP Chat Test', ${"chat-" + workspace}, ${owner.id})`);
  await db.execute(sql`INSERT INTO workspace_members (workspace_id, user_id, role) VALUES
    (${workspace}, ${owner.id}, 'owner'), (${workspace}, ${member.id}, 'member'), (${workspace}, ${viewer.id}, 'viewer')`);
  const doc = randomUUID(), chunk = randomUUID();
  await withTenant(workspace, async tx => {
    await tx.execute(sql`INSERT INTO index_configs
      (id, workspace_id, name, chunk_strategy, chunk_size, chunk_overlap, embedding_provider, embedding_model, config_hash, is_default)
      VALUES (${recipe}, ${workspace}, 'default', 'recursive', 512, 64, 'scripted', 'test', ${hash(recipe)}, true)`);
    await tx.execute(sql`INSERT INTO documents
      (id, workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key, status)
      VALUES (${doc}, ${workspace}, ${owner.id}, 'policy.txt', 'text/plain', ${source.length}, ${hash(source)}, ${doc}, 'ready')`);
    await tx.execute(sql`INSERT INTO document_index_status (workspace_id, document_id, index_config_id, status, chunk_count)
      VALUES (${workspace}, ${doc}, ${recipe}, 'ready', 1)`);
    await tx.execute(sql`INSERT INTO chunks
      (id, workspace_id, document_id, index_config_id, ordinal, content, content_sha256, token_count, char_start, char_end, page_start, page_end)
      VALUES (${chunk}, ${workspace}, ${doc}, ${recipe}, 0, ${source}, ${hash(source)}, 8, 0, ${source.length}, 3, 3)`);
  });
  citation = { ordinal: 1, chunkId: chunk, documentId: doc, filename: "policy.txt", pageStart: 3, pageEnd: 3, snippet: source, score: 0.5 };
  api = createServer(app.app);
  apiUrl = await listen(api);
});

afterAll(async () => {
  for (const g of gates.values()) g.release();
  try {
    await runtime?.service.registry.drain(0);
    await close(api);
    await close(ai);
    await Promise.allSettled([...tasks]);
    await cleanupTestData();
  } finally { await closeDb(); }
});

async function conversation(user = owner) {
  const res = await app.http.post(prefix).set(bearer(user)).send({ title: "Refunds" });
  expect(res.status).toBe(201);
  return res.body.id as string;
}
const path = (cid: string, mid?: string) => prefix + "/" + cid + "/messages" + (mid ? "/" + mid : "");
const input = (content = "How long do refunds take?") => ({ id: randomUUID(), content, pipeline: { topK: 3 } });
async function send(cid: string, body: ReturnType<typeof input>, options: { user?: TestUser; signal?: AbortSignal; url?: string } = {}) {
  return fetch((options.url ?? apiUrl) + path(cid), {
    method: "POST", headers: { ...bearer(options.user ?? owner), "Content-Type": "application/json" },
    body: JSON.stringify(body), signal: options.signal ?? AbortSignal.timeout(20_000),
  });
}
async function events(res: Response) {
  expect(res.status).toBe(200);
  expect(res.headers.get("content-type")).toMatch(/^text\/event-stream/);
  const decoder = new SseDecoder();
  const frames = [...decoder.push(new Uint8Array(await res.arrayBuffer()))];
  decoder.finish();
  return frames.flatMap(f => f.kind === "event" ? [{ id: f.id, name: f.name, data: JSON.parse(f.data) }] : []);
}
async function stored(cid: string, mid: string) {
  const r = await app.http.get(path(cid, mid)).set(bearer(owner));
  expect(r.status).toBe(200);
  return r.body;
}
async function waitFor<T>(read: () => Promise<T>, condition: (value: T) => boolean, timeout = 5000): Promise<T> {
  const end = Date.now() + timeout;
  do {
    const value = await read();
    if (condition(value)) return value;
    await delay(25);
  } while (Date.now() < end);
  throw new Error("Timed out waiting for durable chat state");
}

it("keeps the conversation API disabled without a configured runtime", async () => {
  const disabled = makeApp();
  expect((await disabled.http.get(prefix).set(bearer(owner))).status).toBe(404);
  const ready = await disabled.http.get("/readyz");
  expect(ready.body).toEqual({ status: "ready", checks: { postgres: "ok" } });
});
it("readiness includes only the private service transport, not model calls", async () => {
  const n = seen.length;
  expect((await app.http.get("/readyz")).body).toEqual({ status: "ready", checks: { postgres: "ok", ai: "ok" } });
  healthy = false;
  try {
    const response = await app.http.get("/readyz");
    expect(response.status).toBe(503);
    expect(response.body).toEqual({ status: "not_ready", checks: { postgres: "ok", ai: "down" } });
    expect((await app.http.get("/healthz")).status).toBe(200);
  } finally { healthy = true; }
  expect(seen).toHaveLength(n);
});
it("validates authentication, roles, membership and conversation ownership before calling AI", async () => {
  const cid = await conversation(), n = seen.length;
  const body = input();
  expect((await app.http.get(prefix)).status).toBe(401);
  expect((await app.http.get(prefix).set(bearer(outsider))).status).toBe(404);
  expect((await app.http.post(prefix).set(bearer(viewer)).send({})).status).toBe(403);
  expect((await app.http.post(path(cid)).set(bearer(viewer)).send(body)).status).toBe(403);
  expect((await app.http.post(path(cid)).send(body)).status).toBe(401);
  expect((await app.http.post(path(cid)).set(bearer(outsider)).send(body)).status).toBe(404);
  expect((await app.http.get(prefix + "/" + cid).set(bearer(member))).status).toBe(404);
  expect((await app.http.get(path(cid)).set(bearer(member))).status).toBe(404);
  expect((await app.http.post(path(cid)).set(bearer(member)).send(body)).status).toBe(404);
  const list = await app.http.get(prefix).set(bearer(member));
  expect(list.body.items).toEqual([]);
  expect(seen).toHaveLength(n);
});
it("rejects extra identity, model, invalid IDs, invalid limits and wrong media type before admission", async () => {
  const cid = await conversation(), n = seen.length;
  for (const body of [{ ...input(), workspaceId: workspace }, { ...input(), model: "override" },
    { ...input(), id: "not-a-uuid" }, { ...input(), pipeline: { topK: 21 } }]) {
    expect((await app.http.post(path(cid)).set(bearer(owner)).send(body)).status).toBe(422);
  }
  expect((await app.http.post(path(cid)).set(bearer(owner)).type("text/plain").send("plain")).status).toBe(415);
  expect((await app.http.get(prefix + "?limit=0").set(bearer(owner))).status).toBe(422);
  expect((await app.http.get(prefix + "/invalid").set(bearer(owner))).status).toBe(422);
  expect((await app.http.get(path(cid)).set(bearer(owner))).body.items).toEqual([]);
  expect(seen).toHaveLength(n);
});
it("signs trusted identity, streams steps, commits the final answer, and replays without a new run", async () => {
  const cid = await conversation(), body = input(), n = seen.length;
  const result = await events(await send(cid, body));
  expect(result.map(f => f.id)).toEqual(result.map((_, i) => i + 1));
  expect(result[0]).toMatchObject({ name: "message.accepted", data: { userMessageId: body.id, replayed: false } });
  expect(result.slice(-3).map(f => f.name)).toEqual(["token", "citations", "message.completed"]);
  expect(result.filter(f => f.name === "token")).toHaveLength(1);
  expect(result.at(-3)?.data.text).toBe(answer);
  expect(seen).toHaveLength(n + 1);
  const call = seen.at(-1)!;
  expect(call).toMatchObject({ wid: workspace, uid: owner.id, body: { question: body.content, index_config_id: recipe, pipeline_config: { top_k: 3 }, conversation: [] } });
  expect(result.at(-1)?.data).toMatchObject({ runId: call.runId, status: "complete", grounded: true, priceKnown: false, replayed: false });
  const saved = await stored(cid, body.id);
  expect(saved).toMatchObject({ status: "complete", answer, final: { runId: call.runId, grounded: true }, citations: [{ ordinal: 1, chunkId: citation.chunkId, filename: "policy.txt", page: 3 }] });
  expect((await app.http.get(path(cid)).set(bearer(owner))).body.items).toEqual([saved]);

  const replay = await events(await send(cid, body));
  expect(replay.map(f => f.name)).toEqual(["message.accepted", "token", "citations", "message.completed"]);
  expect(replay.at(-1)?.data).toMatchObject({ runId: call.runId, replayed: true });
  expect(seen).toHaveLength(n + 1);
  const mismatch = await send(cid, { ...body, content: "Altered question" });
  expect(mismatch.status).toBe(422);
  await mismatch.body?.cancel();
  expect(seen).toHaveLength(n + 1);

  const second = input("Follow-up");
  expect((await events(await send(cid, second))).at(-1)?.name).toBe("message.completed");
  expect(seen.at(-1)?.body.conversation).toEqual([{ role: "user", content: body.content }, { role: "assistant", content: answer }]);
});
it("rejects a final not identical to the durable run and never emits its text", async () => {
  const cid = await conversation(), body = input("Forged final");
  const result = await events(await send(cid, body));
  expect(result.some(f => f.name === "token" || f.name === "citations" || f.name === "message.completed")).toBe(false);
  expect(result.at(-1)).toMatchObject({ name: "error", data: { code: "run_integrity", recorded: true } });
  expect(await stored(cid, body.id)).toMatchObject({ status: "failed", answer: "", final: null, citations: [] });
});
it("enforces the recorded daily budget before opening a new stream", async () => {
  const cid = await conversation(), n = seen.length;
  await db.execute(sql`UPDATE workspaces SET settings='{"daily_budget_usd":0}'::jsonb WHERE id=${workspace}`);
  try {
    const r = await send(cid, input());
    expect(r.status).toBe(429);
    expect(await r.json()).toMatchObject({ code: "daily_budget_exceeded" });
    expect(seen).toHaveLength(n);
  } finally { await db.execute(sql`UPDATE workspaces SET settings='{}'::jsonb WHERE id=${workspace}`); }
});
it("only the authenticated conversation owner can cancel an active stream", async () => {
  const cid = await conversation(), body = input("Hold cancellation");
  const release = gate(body.content);
  try {
    const res = await send(cid, body);
    await waitFor(() => stored(cid, body.id), r => r.status === "streaming");
    const cancel = path(cid, body.id) + "/cancel";
    expect((await app.http.post(cancel).set(bearer(member))).status).toBe(404);
    expect((await app.http.post(cancel).set(bearer(owner))).status).toBe(202);
    const result = await events(res);
    expect(result.at(-1)).toMatchObject({ name: "error", data: { code: "cancelled", recorded: true } });
    expect(result.some(f => f.name === "token")).toBe(false);
    expect(await stored(cid, body.id)).toMatchObject({ status: "failed", errorCode: "cancelled", answer: "" });
    const again = await app.http.post(cancel).set(bearer(owner));
    expect(again.status).toBe(200);
    expect(again.body).toEqual({ status: "already_terminal" });
  } finally { release(); }
});
it("browser disconnect does not cancel an admitted turn; persisted result is replayable", async () => {
  const cid = await conversation(), body = input("Disconnect then finish"), n = seen.length;
  const release = gate(body.content), abort = new AbortController();
  try {
    const res = await send(cid, body, { signal: abort.signal });
    await waitFor(() => stored(cid, body.id), r => r.status === "streaming");
    abort.abort();
    await res.body?.cancel().catch(() => undefined);
    release();
    const saved = await waitFor(() => stored(cid, body.id), r => r.status === "complete");
    expect(saved.answer).toBe(answer);
    await waitFor(async () => runtime.service.registry.size, n => n === 0);
    expect((await events(await send(cid, body))).at(-1)?.data.replayed).toBe(true);
    expect(seen).toHaveLength(n + 1);
  } finally { abort.abort(); release(); }
});
it("rate limits by authenticated user and workspace, not browser IP", async () => {
  const cid = await conversation(), n = seen.length;
  const build = (userRatePerMinute: number, workspaceRatePerMinute: number) =>
    makeApp({ RATE_LIMIT_ENABLED: "true" }, { chat: { ...runtime, config: { ...runtime.config, userRatePerMinute, workspaceRatePerMinute } } });
  const perUser = build(1, 50);
  expect((await perUser.http.post(path(cid)).set(bearer(owner)).send({})).status).toBe(422);
  expect((await perUser.http.post(path(cid)).set(bearer(owner)).send({})).status).toBe(429);
  expect((await perUser.http.post(path(cid)).set(bearer(member)).send({})).status).toBe(422);
  const perWorkspace = build(50, 1);
  expect((await perWorkspace.http.post(path(cid)).set(bearer(owner)).send({})).status).toBe(422);
  const limited = await perWorkspace.http.post(path(cid)).set(bearer(member)).send({});
  expect(limited.status).toBe(429);
  expect(limited.body.code).toBe("rate_limited");
  expect(seen).toHaveLength(n);
});

it("real server SIGTERM drains detached turns before closing PostgreSQL", async () => {
  const cid = await conversation(), body = input("Hold shutdown");
  const release = gate(body.content), abort = new AbortController();
  // Reserve an ephemeral port, then let the actual server entrypoint own it.
  const reservation = createServer();
  const url = await listen(reservation);
  await close(reservation);
  const child = spawn(process.execPath, ["--import", "tsx", "src/server.ts"], {
    cwd: pathUtil.resolve(__dirname, "../.."),
    env: { ...process.env, ...Object.fromEntries(UPLOAD_ENV_KEYS.map(k => [k, ""])),
      NODE_ENV: "test", PORT: new URL(url).port, LOG_LEVEL: "silent", JWT_ACCESS_SECRET: TEST_SECRET,
      RATE_LIMIT_ENABLED: "false", AI_SERVICE_URL: aiUrl, INTERNAL_JWT_SECRET: SERVICE_SECRET,
      INTERNAL_JWT_ISSUER: "assay-api", INTERNAL_JWT_AUDIENCE: "assay-ai",
      AI_CONNECT_TIMEOUT_MS: "5000", AI_STREAM_IDLE_TIMEOUT_MS: "10000", AI_TOTAL_TIMEOUT_MS: "20000",
      CHAT_CAPACITY: "4", CHAT_PER_USER: "1", CHAT_PER_WORKSPACE: "2", CHAT_LEASE_MS: "120000",
      CHAT_HEARTBEAT_MS: "15000", CHAT_SHUTDOWN_GRACE_MS: "50", CHAT_BROWSER_WRITE_TIMEOUT_MS: "3000",
      RATE_LIMIT_CHAT_PER_MIN: "15", RATE_LIMIT_CHAT_WORKSPACE_PER_MIN: "60",
    },
    stdio: ["ignore", "ignore", "ignore"],
  });
  const exited = once(child, "exit");
  try {
    await waitFor(async () => {
      if (child.exitCode !== null) throw new Error("Chat server exited before listening");
      try { return (await fetch(url + "/healthz", { signal: AbortSignal.timeout(500) })).ok; }
      catch { return false; }
    }, Boolean, 10_000);
    const res = await send(cid, body, { signal: abort.signal, url });
    expect(res.status).toBe(200);
    await waitFor(() => stored(cid, body.id), r => r.status === "streaming");
    abort.abort();
    await res.body?.cancel().catch(() => undefined);
    child.kill("SIGTERM");
    const [code, signal] = await Promise.race([exited, delay(12_000, undefined, { ref: false }).then(() => { throw new Error("Chat server shutdown timed out"); })]);
    expect([code, signal]).toEqual([0, null]);
    expect(await stored(cid, body.id)).toMatchObject({ status: "failed", errorCode: "server_shutdown", answer: "", final: null });
  } finally {
    abort.abort(); release();
    if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
    await exited.catch(() => undefined);
  }
}, 35_000);
