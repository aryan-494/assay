import { randomUUID } from "node:crypto";
import { eq, inArray, like } from "drizzle-orm";
import pino from "pino";
import request from "supertest";
import { createApp, type AppDeps } from "../../src/app";
import { loadConfig } from "../../src/config/env";
import { db } from "../../src/db/client";
import { users, workspaces } from "../../src/db/schema";

export const TEST_DOMAIN = "@test.assay";
export const TEST_SECRET = "test-secret-test-secret-test-secret-123456";

/** Builds a fully wired app with cheap Argon2 settings and rate limiting off (tests opt in). */
export function makeApp(overrides: Record<string, string> = {}, deps: AppDeps = {}) {
  const config = loadConfig({
    NODE_ENV: "test",
    DATABASE_URL: process.env["DATABASE_URL"] ?? "postgresql://unused",
    JWT_ACCESS_SECRET: TEST_SECRET,
    ARGON2_MEMORY_KIB: "1024",
    ARGON2_TIME_COST: "1",
    RATE_LIMIT_ENABLED: "false",
    CORS_ORIGINS: "http://localhost:3000",
    ...overrides,
  });
  const ctx = createApp(config, pino({ level: "silent" }), deps);
  return { ...ctx, config, http: request(ctx.app) };
}
export type TestApp = ReturnType<typeof makeApp>;

export const uniqueEmail = (tag = "u") => `${tag}-${randomUUID().slice(0, 8)}${TEST_DOMAIN}`;
export const PASSWORD = "correct horse battery staple";

export interface TestUser {
  id: string;
  email: string;
  password: string;
  accessToken: string;
  refreshCookie: string; // raw value of assay_rt
}

export function cookieValue(setCookie: string[] | string | undefined, name = "assay_rt"): string | undefined {
  const list = Array.isArray(setCookie) ? setCookie : setCookie ? [setCookie] : [];
  const line = list.find((c) => c.startsWith(`${name}=`));
  if (!line) return undefined;
  const value = line.split(";")[0]!.slice(name.length + 1);
  return value === "" ? undefined : value;
}

export async function registerUser(app: TestApp, tag = "u"): Promise<TestUser> {
  const email = uniqueEmail(tag);
  const res = await app.http.post("/v1/auth/register").send({ email, password: PASSWORD, displayName: `User ${tag}` });
  if (res.status !== 201) throw new Error(`register failed: ${res.status} ${JSON.stringify(res.body)}`);
  return {
    id: res.body.user.id,
    email,
    password: PASSWORD,
    accessToken: res.body.accessToken,
    refreshCookie: cookieValue(res.headers["set-cookie"])!,
  };
}

export const bearer = (u: Pick<TestUser, "accessToken">) => ({ Authorization: `Bearer ${u.accessToken}` });

export const refresh = (app: TestApp, cookie: string | undefined) => {
  const req = app.http.post("/v1/auth/refresh").set("X-Requested-With", "test");
  return cookie ? req.set("Cookie", `assay_rt=${cookie}`) : req;
};

/** Deletes everything created by tests (all test users end with @test.assay). */
export async function cleanupTestData(): Promise<void> {
  const rows = await db.select({ id: users.id }).from(users).where(like(users.email, `%${TEST_DOMAIN}`));
  const ids = rows.map((r) => r.id);
  if (ids.length === 0) return;
  await db.delete(workspaces).where(inArray(workspaces.createdBy, ids));
  await db.delete(users).where(inArray(users.id, ids));
}

export const userRow = async (id: string) => (await db.select().from(users).where(eq(users.id, id)))[0]!;
