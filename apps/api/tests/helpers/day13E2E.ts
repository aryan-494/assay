/** Shared opt-in fixture. Real Express, Uvicorn and PostgreSQL; no Gemini.
 * Never touches another user's workspace or prints environment values.
 */
import { spawn, type ChildProcess } from "node:child_process";
import { createHash, randomBytes, randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";
import { eq, sql } from "drizzle-orm";
import pino from "pino";
import { loadOptionalChatConfig } from "../../src/config/chat";
import { db } from "../../src/db/client";
import { users, workspaces } from "../../src/db/schema";
import { withTenant } from "../../src/db/withTenant";
import { createChatRuntime } from "../../src/modules/chat/chat.runtime";
import { bearer, makeApp, registerUser, TEST_SECRET, type TestApp, type TestUser } from "./testApp";

export const AI_DIR = fileURLToPath(new URL("../../../ai/", import.meta.url));
export const WEB_DIR = fileURLToPath(new URL("../../../web/", import.meta.url));
export const QUESTION = "How many days do refunds take?";
export const answerFor = (days: number) => `Refunds are issued within ${days} days [1].`;
const hash = (text: string) => createHash("sha256").update(text).digest();

export async function until<T>(read: () => Promise<T>, condition: (value: T) => boolean, label: string, ms = 15_000): Promise<T> {
  const end = Date.now() + ms;
  do {
    const value = await read();
    if (condition(value)) return value;
    await delay(75);
  } while (Date.now() < end);
  throw new Error("Timed out: " + label);
}

export async function stopProcess(child: ChildProcess | undefined) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return;
  const ended = once(child, "exit");
  child.kill("SIGTERM");
  if (await Promise.race([ended.then(() => true), delay(10_000, false, { ref: false })])) return;
  child.kill("SIGKILL");
  await Promise.race([ended, delay(2000, undefined, { ref: false })]);
}
async function closeServer(server: Server | undefined) {
  if (!server?.listening) return;
  const closed = once(server, "close");
  server.close();
  server.closeAllConnections();
  await closed;
}

export async function startPython() {
  const python = process.env.ASSAY_PYTHON;
  if (!python || !process.env.DATABASE_URL_WORKER) throw new Error("Set ASSAY_PYTHON and DATABASE_URL_WORKER for the opt-in real-service check.");
  const secret = randomBytes(32).toString("hex");
  const env = { ...process.env, ASSAY_SERVICE_E2E: "1", INTERNAL_JWT_SECRET: secret,
    PYTHONPATH: [path.join(AI_DIR,"src"),path.join(AI_DIR,"tests")].join(path.delimiter),
    PYTHONUNBUFFERED: "1" };
  delete (env as NodeJS.ProcessEnv).GEMINI_API_KEY;
  const child = spawn(python, ["tests/manual/day13_e2e_service.py"], { cwd: AI_DIR, env, stdio: ["ignore","pipe","pipe"] });
  let port = 0, pending = "", exited = false;
  child.on("error", () => { exited = true; });
  child.on("exit", () => { exited = true; });
  child.stderr?.resume(); // do not copy exception text or environment into logs
  child.stdout?.setEncoding("utf8");
  child.stdout?.on("data", data => {
    pending += String(data);
    const match = /^DAY13_E2E_PORT (\d+)$/m.exec(pending);
    if (match) port = Number(match[1]);
    pending = pending.slice(-4096);
  });
  try {
    await until(async () => {
      if (exited) throw new Error("Python test service did not start. Check the isolated service environment and database settings.");
      if (!port) return false;
      return (await fetch(`http://127.0.0.1:${port}/healthz`, { signal: AbortSignal.timeout(1000) }).catch(() => null))?.ok === true;
    }, Boolean, "private service readiness", 30_000);
    return { url: `http://127.0.0.1:${port}`, secret, stop: () => stopProcess(child) };
  } catch (error) { await stopProcess(child); throw error; }
}

export interface TestCorpus {
  user: TestUser; ws: string; recipe: string; doc: string; chunk: string; filename: string; source: string;
}
export async function world(port = 0) {
  const python = await startPython();
  let server: Server | undefined;
  const madeUsers: string[] = [], madeWorkspaces: string[] = [];
  const cfg = loadOptionalChatConfig(TEST_SECRET, {
    AI_SERVICE_URL: python.url, INTERNAL_JWT_SECRET: python.secret,
    AI_CONNECT_TIMEOUT_MS: "10000", AI_STREAM_IDLE_TIMEOUT_MS: "15000", AI_TOTAL_TIMEOUT_MS: "45000",
  })!;
  const runtime = createChatRuntime(cfg, TEST_SECRET, pino({level:"silent"}));
  let app: TestApp;
  try { app = makeApp({}, { chat: runtime }); }
  catch (error) { await python.stop(); throw error; }
  async function stop() {
    try {
      await runtime.service.registry.drain(0);
      await closeServer(server);
      await python.stop();
      for (const id of madeWorkspaces) await db.delete(workspaces).where(eq(workspaces.id,id));
      for (const id of madeUsers) await db.delete(users).where(eq(users.id,id));
    } finally { await python.stop(); }
  }
  try {
    server = createServer(app.app);
    server.listen(port,"127.0.0.1");
    await once(server,"listening");
  } catch (error) { await stop(); throw error; }
  const url = "http://127.0.0.1:" + (server.address() as AddressInfo).port;
  async function seed(days: 14 | 21): Promise<TestCorpus> {
    const user = await registerUser(app, "day13-http");
    madeUsers.push(user.id);
    const ws = randomUUID(), recipe = randomUUID(), doc = randomUUID(), chunk = randomUUID();
    const filename = `policy-${days}.txt`, source = `Refunds are issued within ${days} days.`;
    await db.execute(sql`INSERT INTO workspaces (id,name,slug,created_by)
      VALUES (${ws}, ${"Day 13 test " + days}, ${"e2e-" + ws}, ${user.id})`);
    madeWorkspaces.push(ws);
    await db.execute(sql`INSERT INTO workspace_members (workspace_id,user_id,role) VALUES (${ws},${user.id},'owner')`);
    await withTenant(ws, async tx => {
      await tx.execute(sql`INSERT INTO index_configs
        (id,workspace_id,name,chunk_strategy,chunk_size,chunk_overlap,embedding_provider,embedding_model,config_hash,is_default)
        VALUES (${recipe},${ws},'default','recursive',512,64,'scripted','test',${hash(recipe)},true)`);
      await tx.execute(sql`INSERT INTO documents
        (id,workspace_id,uploaded_by,filename,mime_type,size_bytes,content_sha256,storage_key,status)
        VALUES (${doc},${ws},${user.id},${filename},'text/plain',${source.length},${hash(source)},${doc},'ready')`);
      await tx.execute(sql`INSERT INTO document_index_status (workspace_id,document_id,index_config_id,status,chunk_count)
        VALUES (${ws},${doc},${recipe},'ready',1)`);
      await tx.execute(sql`INSERT INTO chunks
        (id,workspace_id,document_id,index_config_id,ordinal,content,content_sha256,token_count,char_start,char_end,page_start,page_end)
        VALUES (${chunk},${ws},${doc},${recipe},0,${source},${hash(source)},8,0,${source.length},3,3)`);
    });
    return { user,ws,recipe,doc,chunk,filename,source };
  }
  return { url, app, seed, stop, python };
}
export type World = Awaited<ReturnType<typeof world>>;
export const prefix = (c: TestCorpus) => `/v1/workspaces/${c.ws}/conversations`;
export const messages = (c: TestCorpus,cid: string) => prefix(c)+"/"+cid+"/messages";
export async function newConversation(app: TestApp,c: TestCorpus) {
  const res = await app.http.post(prefix(c)).set(bearer(c.user)).send({title:"Refund policy"});
  if (res.status !== 201) throw new Error("Test conversation creation failed: " + res.status);
  return res.body.id as string;
}
