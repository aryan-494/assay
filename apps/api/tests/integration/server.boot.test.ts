// Boots the REAL server process (src/server.ts) in the three upload-configuration scenarios.
import { spawn, type ChildProcess } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import S3rver from "s3rver";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { closeDb } from "../../src/db/client";
import { UPLOAD_ENV_KEYS } from "../../src/config/uploads";
import { cleanupTestData, uniqueEmail } from "../helpers/testApp";

const API_PORT = 4611;
const S3_PORT = 4612;
const BASE = `http://127.0.0.1:${API_PORT}`;

/** Blank every upload variable (dotenv never overrides a variable that is already set, even to ""). */
const blankUploads = Object.fromEntries(UPLOAD_ENV_KEYS.map((k) => [k, ""]));

let children: ChildProcess[] = [];
let s3: { run(): Promise<unknown>; close(): Promise<void> };
let dir: string;

function boot(extra: Record<string, string>) {
  let out = "";
  const child = spawn(process.execPath, ["--import", "tsx", "src/server.ts"], {
    cwd: path.resolve(__dirname, "../.."),
    env: { ...process.env, ...blankUploads, AI_SERVICE_URL: "", PORT: String(API_PORT), NODE_ENV: "test", LOG_LEVEL: "info", ...extra },
  });
  children.push(child);
  child.stdout.on("data", (d) => (out += d));
  child.stderr.on("data", (d) => (out += d));
  const exited = new Promise<number | null>((res) => child.on("exit", (code) => res(code)));
  return { child, exited, output: () => out };
}

async function waitUp(timeoutMs = 20_000) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try { if ((await fetch(`${BASE}/healthz`)).ok) return; } catch { /* not yet */ }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error("server did not come up");
}
async function stop(p: ReturnType<typeof boot>) {
  p.child.kill("SIGTERM");
  await Promise.race([p.exited, new Promise((r) => setTimeout(r, 5000))]);
  if (p.child.exitCode === null) p.child.kill("SIGKILL");
}

/** Register a user, create a workspace, then GET its documents list. */
async function documentsStatus() {
  const json = { "Content-Type": "application/json" };
  const reg = await fetch(`${BASE}/v1/auth/register`, {
    method: "POST", headers: json,
    body: JSON.stringify({ email: uniqueEmail("boot"), password: "correct horse battery staple", displayName: "Boot Test" }),
  });
  const { accessToken } = (await reg.json()) as { accessToken: string };
  const auth = { ...json, Authorization: `Bearer ${accessToken}` };
  const ws = (await (await fetch(`${BASE}/v1/workspaces`, { method: "POST", headers: auth, body: JSON.stringify({ name: "Boot WS" }) })).json()) as { slug: string };
  const me = await fetch(`${BASE}/v1/me`, { headers: auth });
  const docs = await fetch(`${BASE}/v1/workspaces/${ws.slug}/documents`, { headers: auth });
  return { me: me.status, docs: docs.status };
}

beforeAll(async () => {
  dir = await mkdtemp(path.join(os.tmpdir(), "boot-s3-"));
  const S3 = S3rver as unknown as new (o: object) => typeof s3;
  s3 = new S3({ port: S3_PORT, address: "127.0.0.1", silent: true, directory: dir, configureBuckets: [] });
  await s3.run();
});
afterAll(async () => {
  for (const c of children) if (c.exitCode === null) c.kill("SIGKILL");
  await s3.close();
  await rm(dir, { recursive: true, force: true });
  await cleanupTestData();
  await closeDb();
});

describe("server boot with optional uploads", () => {
  it("scenario 1: no upload variables -> boots, Day 2/3 work, no S3, no upload routes", async () => {
    const p = boot({});
    try {
      await waitUp();
      const ready = await fetch(`${BASE}/readyz`);
      expect(ready.status).toBe(200);
      expect(((await ready.json()) as { checks: Record<string, string> }).checks).toEqual({ postgres: "ok" }); // no storage check
      const r = await documentsStatus();
      expect(r.me).toBe(200);   // Day 3 auth + workspaces unchanged
      expect(r.docs).toBe(404); // document routes are not mounted
    } finally { await stop(p); }
  }, 40_000);

  it("scenario 2: partial config -> exits 1 naming the missing variables, no values, no listen", async () => {
    const p = boot({ S3_BUCKET: "bucket-name-x", S3_SECRET_KEY: "super-secret-should-not-print" });
    const code = await p.exited;
    expect(code).toBe(1);
    const out = p.output();
    expect(out).toMatch(/missing: S3_ACCESS_KEY, EMBEDDING_PROVIDER, EMBEDDING_MODEL/);
    expect(out).not.toContain("super-secret-should-not-print");
    expect(out).not.toContain("bucket-name-x");
    expect(out).not.toContain("api listening");
  }, 40_000);

  it("scenario 3: complete config -> S3 initialised (bucket created), storage checked, upload routes on", async () => {
    const p = boot({
      S3_ENDPOINT: `http://127.0.0.1:${S3_PORT}`, S3_BUCKET: "assay-boot", S3_ACCESS_KEY: "S3RVER", S3_SECRET_KEY: "S3RVER",
      S3_CREATE_BUCKET: "true", EMBEDDING_PROVIDER: "boot-test", EMBEDDING_MODEL: "boot-model",
    });
    try {
      await waitUp();
      const ready = await fetch(`${BASE}/readyz`);
      expect(ready.status).toBe(200);
      expect(((await ready.json()) as { checks: Record<string, string> }).checks).toEqual({ postgres: "ok", storage: "ok" });
      const r = await documentsStatus();
      expect(r.me).toBe(200);
      expect(r.docs).toBe(200); // document routes are mounted
    } finally { await stop(p); }
  }, 40_000);
});
