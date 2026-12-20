import { SignJWT } from "jose";
import { eq } from "drizzle-orm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { closeDb, db } from "../../src/db/client";
import { refreshTokens, users } from "../../src/db/schema";
import { sha256 } from "../../src/lib/crypto";
import { createPasswordHasher } from "../../src/lib/password";
import {
  PASSWORD, TEST_SECRET, bearer, cleanupTestData, cookieValue, makeApp, refresh, registerUser, uniqueEmail, userRow,
  type TestApp,
} from "../helpers/testApp";

let app: TestApp;
beforeAll(async () => {
  await cleanupTestData();
  app = makeApp();
});
afterAll(async () => {
  await cleanupTestData();
  await closeDb();
});

const tokensOf = (userId: string) => db.select().from(refreshTokens).where(eq(refreshTokens.userId, userId));

describe("POST /v1/auth/register", () => {
  it("creates the account, returns an access token and sets a locked-down refresh cookie", async () => {
    const email = uniqueEmail("reg");
    const res = await app.http.post("/v1/auth/register").send({ email, password: PASSWORD, displayName: "Ada" });
    expect(res.status).toBe(201);
    expect(res.body).toMatchObject({ tokenType: "Bearer", expiresIn: 900, user: { email, displayName: "Ada" } });
    expect(res.body.accessToken.split(".")).toHaveLength(3);
    expect(JSON.stringify(res.body)).not.toMatch(/password|refresh/i); // nothing sensitive in the body
    expect(res.headers["cache-control"]).toBe("no-store");

    const cookie = (res.headers["set-cookie"] as unknown as string[]).find((c) => c.startsWith("assay_rt="))!;
    expect(cookie).toMatch(/HttpOnly/i);
    expect(cookie).toMatch(/SameSite=Strict/i);
    expect(cookie).toMatch(/Path=\/v1\/auth/);
    expect(cookie).toMatch(/Expires=/);
  });

  it("stores an argon2id hash, and only the SHA-256 of the refresh token", async () => {
    const u = await registerUser(app, "store");
    const row = await userRow(u.id);
    expect(row.passwordHash).toMatch(/^\$argon2id\$/);
    expect(row.passwordHash).not.toContain(PASSWORD);

    const [t] = await tokensOf(u.id);
    expect(t!.tokenHash.equals(sha256(u.refreshCookie))).toBe(true);
    expect(t!.tokenHash.toString("utf8")).not.toContain(u.refreshCookie);
  });

  it("rejects a duplicate email, ignoring case", async () => {
    const u = await registerUser(app, "dup");
    const res = await app.http.post("/v1/auth/register").send({ email: u.email.toUpperCase(), password: PASSWORD, displayName: "X" });
    expect(res.status).toBe(409);
    expect(res.body.code).toBe("email_taken");
    expect(res.type).toBe("application/problem+json");
  });

  it("is race-safe: 12 simultaneous registrations of one email give exactly one account", async () => {
    const email = uniqueEmail("race");
    const results = await Promise.all(
      Array.from({ length: 12 }, () => app.http.post("/v1/auth/register").send({ email, password: PASSWORD, displayName: "R" })),
    );
    expect(results.filter((r) => r.status === 201)).toHaveLength(1);
    expect(results.filter((r) => r.status === 409)).toHaveLength(11);
    expect(await db.select().from(users).where(eq(users.email, email))).toHaveLength(1);
  });

  it.each([
    ["weak password", { email: "a@b.co", password: "short", displayName: "A" }],
    ["common password", { email: "a@b.co", password: "password123", displayName: "A" }],
    ["bad email", { email: "not-an-email", password: PASSWORD, displayName: "A" }],
    ["empty name", { email: "a@b.co", password: PASSWORD, displayName: " " }],
    ["unknown field (mass assignment)", { email: "a@b.co", password: PASSWORD, displayName: "A", id: "x", disabledAt: null }],
    ["missing body", undefined],
  ])("422 for %s, without echoing the password", async (_name, body) => {
    const res = await app.http.post("/v1/auth/register").send(body as object);
    expect(res.status).toBe(422);
    expect(res.body.code).toBe("validation_failed");
    expect(JSON.stringify(res.body)).not.toContain(PASSWORD);
  });
});

describe("POST /v1/auth/login", () => {
  it("logs in with the right password (email case-insensitive)", async () => {
    const u = await registerUser(app, "login");
    const res = await app.http.post("/v1/auth/login").send({ email: u.email.toUpperCase(), password: PASSWORD });
    expect(res.status).toBe(200);
    expect(res.body.user.id).toBe(u.id);
    expect(cookieValue(res.headers["set-cookie"])).toBeTruthy();
  });

  it("gives the SAME answer for a wrong password and an unknown email", async () => {
    const u = await registerUser(app, "enum");
    const wrong = await app.http.post("/v1/auth/login").send({ email: u.email, password: "definitely wrong pw" });
    const unknown = await app.http.post("/v1/auth/login").send({ email: uniqueEmail("ghost"), password: "definitely wrong pw" });
    expect(wrong.status).toBe(401);
    expect(unknown.status).toBe(401);
    const strip = ({ requestId, ...rest }: Record<string, unknown>) => rest;
    expect(strip(wrong.body)).toEqual(strip(unknown.body));
    expect(wrong.body.code).toBe("invalid_credentials");
  });

  it("refuses a disabled account (403) only after the password was correct", async () => {
    const u = await registerUser(app, "disabled");
    await db.update(users).set({ disabledAt: new Date().toISOString() }).where(eq(users.id, u.id));
    const ok = await app.http.post("/v1/auth/login").send({ email: u.email, password: PASSWORD });
    expect(ok.status).toBe(403);
    expect(ok.body.code).toBe("account_disabled");
    const bad = await app.http.post("/v1/auth/login").send({ email: u.email, password: "wrong wrong wrong" });
    expect(bad.status).toBe(401);
  });

  it("silently upgrades a hash made with weaker Argon2 settings", async () => {
    const weak = createPasswordHasher({ memoryCost: 1024, timeCost: 1 });
    const email = uniqueEmail("rehash");
    const [row] = await db.insert(users).values({ email, passwordHash: await weak.hash(PASSWORD), displayName: "R" }).returning();

    const stronger = makeApp({ ARGON2_MEMORY_KIB: "2048", ARGON2_TIME_COST: "2" });
    const res = await stronger.http.post("/v1/auth/login").send({ email, password: PASSWORD });
    expect(res.status).toBe(200);
    const after = await userRow(row!.id);
    expect(after.passwordHash).not.toBe(row!.passwordHash);
    expect(after.passwordHash).toContain("m=2048,t=2");
    // and the new hash still works
    expect((await stronger.http.post("/v1/auth/login").send({ email, password: PASSWORD })).status).toBe(200);
  });
});

describe("access token handling on GET /v1/me", () => {
  it("returns the profile for a valid token", async () => {
    const u = await registerUser(app, "me");
    const res = await app.http.get("/v1/me").set(bearer(u));
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({ id: u.id, email: u.email, workspaces: [] });
    expect(res.body.passwordHash).toBeUndefined();
  });

  it("401 missing_token without a header or with a non-Bearer scheme", async () => {
    expect((await app.http.get("/v1/me")).body.code).toBe("missing_token");
    expect((await app.http.get("/v1/me").set("Authorization", "Basic abc")).body.code).toBe("missing_token");
  });

  it("401 invalid_token for garbage and for a tampered signature", async () => {
    const u = await registerUser(app, "tamper");
    expect((await app.http.get("/v1/me").set("Authorization", "Bearer abc.def.ghi")).body.code).toBe("invalid_token");
    const tampered = u.accessToken.slice(0, -3) + (u.accessToken.endsWith("AAA") ? "BBB" : "AAA");
    const res = await app.http.get("/v1/me").set("Authorization", `Bearer ${tampered}`);
    expect(res.status).toBe(401);
    expect(res.headers["www-authenticate"]).toContain("Bearer");
  });

  it("401 token_expired for an expired token (so the client knows to refresh)", async () => {
    const u = await registerUser(app, "exp");
    const expired = await new SignJWT({}).setProtectedHeader({ alg: "HS256" }).setSubject(u.id).setIssuer("assay-api")
      .setAudience("assay-web").setIssuedAt(1_000).setExpirationTime(2_000).sign(new TextEncoder().encode(TEST_SECRET));
    const res = await app.http.get("/v1/me").set("Authorization", `Bearer ${expired}`);
    expect(res.body.code).toBe("token_expired");
  });

  it("a token for a deleted user is rejected", async () => {
    const u = await registerUser(app, "gone");
    await db.delete(users).where(eq(users.id, u.id));
    expect((await app.http.get("/v1/me").set(bearer(u))).status).toBe(401);
  });
});

describe("refresh token rotation", () => {
  it("rejects calls without the CSRF header (403) or without a cookie (401)", async () => {
    const u = await registerUser(app, "csrf");
    const noHeader = await app.http.post("/v1/auth/refresh").set("Cookie", `assay_rt=${u.refreshCookie}`);
    expect(noHeader.status).toBe(403);
    expect(noHeader.body.code).toBe("csrf_header_missing");
    const noCookie = await refresh(app, undefined);
    expect(noCookie.status).toBe(401);
    expect(noCookie.body.code).toBe("missing_refresh");
    // the rejected request must not have consumed the token
    expect((await refresh(app, u.refreshCookie)).status).toBe(200);
  });

  it("issues a NEW refresh token, retires the old one and links them", async () => {
    const u = await registerUser(app, "rot");
    const res = await refresh(app, u.refreshCookie);
    expect(res.status).toBe(200);
    const next = cookieValue(res.headers["set-cookie"])!;
    expect(next).toBeTruthy();
    expect(next).not.toBe(u.refreshCookie);
    expect((await app.http.get("/v1/me").set({ Authorization: `Bearer ${res.body.accessToken}` })).status).toBe(200);

    const rows = await tokensOf(u.id);
    expect(rows).toHaveLength(2);
    const old = rows.find((r) => r.tokenHash.equals(sha256(u.refreshCookie)))!;
    const fresh = rows.find((r) => r.tokenHash.equals(sha256(next)))!;
    expect(old.revokedAt).not.toBeNull();
    expect(old.replacedBy).toBe(fresh.id);
    expect(fresh.revokedAt).toBeNull();
    expect(fresh.familyId).toBe(old.familyId);
  });

  it("detects REUSE of a rotated token and revokes the whole family", async () => {
    const u = await registerUser(app, "reuse");
    const first = await refresh(app, u.refreshCookie);
    const second = cookieValue(first.headers["set-cookie"])!;

    // an attacker (or a stale tab) replays the original token
    const replay = await refresh(app, u.refreshCookie);
    expect(replay.status).toBe(401);
    expect(replay.body.code).toBe("refresh_reuse_detected");

    // the legitimate newest token is now dead too: forced re-login
    const afterwards = await refresh(app, second);
    expect(afterwards.status).toBe(401);
    expect((await tokensOf(u.id)).every((r) => r.revokedAt !== null)).toBe(true);

    // and logging in again works normally with a fresh family
    expect((await app.http.post("/v1/auth/login").send({ email: u.email, password: PASSWORD })).status).toBe(200);
  });

  it("only revokes the attacked family, not the user's other devices", async () => {
    const u = await registerUser(app, "multi");
    const laptop = u.refreshCookie;
    const phone = cookieValue((await app.http.post("/v1/auth/login").send({ email: u.email, password: PASSWORD })).headers["set-cookie"])!;
    await refresh(app, laptop); // rotate laptop
    expect((await refresh(app, laptop)).status).toBe(401); // replay on laptop family
    expect((await refresh(app, phone)).status).toBe(200); // phone family unaffected
  });

  it("serialises parallel refreshes of one token: exactly one wins, the family is then revoked", async () => {
    const u = await registerUser(app, "par");
    const results = await Promise.all(Array.from({ length: 6 }, () => refresh(app, u.refreshCookie)));
    expect(results.filter((r) => r.status === 200)).toHaveLength(1);
    expect(results.filter((r) => r.status === 401)).toHaveLength(5);
    // At most ONE child token may exist: no fork of the session.
    const rows = await tokensOf(u.id);
    expect(rows.filter((r) => r.replacedBy !== null)).toHaveLength(1);
    expect(rows.every((r) => r.revokedAt !== null)).toBe(true);
  });

  it("rejects an expired refresh token", async () => {
    const u = await registerUser(app, "old");
    await db.update(refreshTokens).set({ expiresAt: new Date(Date.now() - 1000).toISOString() }).where(eq(refreshTokens.userId, u.id));
    const res = await refresh(app, u.refreshCookie);
    expect(res.status).toBe(401);
    expect(res.body.code).toBe("refresh_expired");
  });

  it("rejects a made-up token and clears the cookie", async () => {
    const res = await refresh(app, "A".repeat(43));
    expect(res.status).toBe(401);
    const cleared = (res.headers["set-cookie"] as unknown as string[]).find((c) => c.startsWith("assay_rt="))!;
    expect(cleared).toMatch(/assay_rt=;/);
  });

  it("revokes the family when the user has been disabled", async () => {
    const u = await registerUser(app, "dis2");
    await db.update(users).set({ disabledAt: new Date().toISOString() }).where(eq(users.id, u.id));
    expect((await refresh(app, u.refreshCookie)).status).toBe(401);
    expect((await tokensOf(u.id)).every((r) => r.revokedAt !== null)).toBe(true);
  });
});

describe("POST /v1/auth/logout", () => {
  it("revokes the session so the token cannot be refreshed any more", async () => {
    const u = await registerUser(app, "out");
    const res = await app.http.post("/v1/auth/logout").set("X-Requested-With", "test").set("Cookie", `assay_rt=${u.refreshCookie}`);
    expect(res.status).toBe(204);
    expect((await refresh(app, u.refreshCookie)).status).toBe(401);
  });
  it("is idempotent and needs the CSRF header", async () => {
    expect((await app.http.post("/v1/auth/logout").set("X-Requested-With", "test")).status).toBe(204);
    expect((await app.http.post("/v1/auth/logout")).status).toBe(403);
  });
});

describe("POST /v1/auth/change-password", () => {
  const change = (u: { accessToken: string }, body: object) => app.http.post("/v1/auth/change-password").set(bearer(u)).send(body);

  it("changes the password, kills every other session, and keeps the caller signed in", async () => {
    const u = await registerUser(app, "chg");
    const otherDevice = cookieValue((await app.http.post("/v1/auth/login").send({ email: u.email, password: PASSWORD })).headers["set-cookie"])!;

    const res = await change(u, { currentPassword: PASSWORD, newPassword: "an entirely new passphrase" });
    expect(res.status).toBe(200);
    const newCookie = cookieValue(res.headers["set-cookie"])!;

    expect((await refresh(app, u.refreshCookie)).status).toBe(401);
    expect((await refresh(app, otherDevice)).status).toBe(401);
    expect((await refresh(app, newCookie)).status).toBe(200);
    expect((await app.http.post("/v1/auth/login").send({ email: u.email, password: PASSWORD })).status).toBe(401);
    expect((await app.http.post("/v1/auth/login").send({ email: u.email, password: "an entirely new passphrase" })).status).toBe(200);
  });

  it("rejects a wrong current password, a weak or identical new password, and anonymous calls", async () => {
    const u = await registerUser(app, "chg2");
    expect((await change(u, { currentPassword: "nope nope nope", newPassword: "an entirely new passphrase" })).body.code).toBe("wrong_password");
    expect((await change(u, { currentPassword: PASSWORD, newPassword: "short" })).status).toBe(422);
    expect((await change(u, { currentPassword: PASSWORD, newPassword: PASSWORD })).body.code).toBe("password_unchanged");
    expect((await app.http.post("/v1/auth/change-password").send({})).status).toBe(401);
  });
});

describe("rate limiting", () => {
  it("blocks repeated FAILED logins per email (429) without affecting other emails", async () => {
    const limited = makeApp({ RATE_LIMIT_ENABLED: "true", RATE_LIMIT_LOGIN_PER_EMAIL_15MIN: "3", RATE_LIMIT_AUTH_PER_15MIN: "100" });
    const u = await registerUser(limited, "rl");
    const other = await registerUser(limited, "rl2");
    for (let i = 0; i < 3; i++) {
      expect((await limited.http.post("/v1/auth/login").send({ email: u.email, password: "bad bad bad bad" })).status).toBe(401);
    }
    const blocked = await limited.http.post("/v1/auth/login").send({ email: u.email, password: "bad bad bad bad" });
    expect(blocked.status).toBe(429);
    expect(blocked.type).toBe("application/problem+json");
    expect(blocked.headers["ratelimit"] ?? blocked.headers["ratelimit-policy"]).toBeTruthy();
    expect((await limited.http.post("/v1/auth/login").send({ email: other.email, password: PASSWORD })).status).toBe(200);
  });

  it("successful logins do not count against the per-email limit", async () => {
    const limited = makeApp({ RATE_LIMIT_ENABLED: "true", RATE_LIMIT_LOGIN_PER_EMAIL_15MIN: "2", RATE_LIMIT_AUTH_PER_15MIN: "100" });
    const u = await registerUser(limited, "rl3");
    for (let i = 0; i < 5; i++) {
      expect((await limited.http.post("/v1/auth/login").send({ email: u.email, password: PASSWORD })).status).toBe(200);
    }
  });

  it("limits login and register per IP", async () => {
    const limited = makeApp({ RATE_LIMIT_ENABLED: "true", RATE_LIMIT_AUTH_PER_15MIN: "3", RATE_LIMIT_LOGIN_PER_EMAIL_15MIN: "100" });
    const codes: number[] = [];
    for (let i = 0; i < 5; i++) codes.push((await limited.http.post("/v1/auth/login").send({ email: uniqueEmail("ip"), password: "whatever1234" })).status);
    expect(codes).toEqual([401, 401, 401, 429, 429]);
  });
});

describe("platform behaviour", () => {
  it("answers /healthz and /readyz", async () => {
    expect((await app.http.get("/healthz")).body).toEqual({ status: "ok" });
    expect((await app.http.get("/readyz")).body).toMatchObject({ status: "ready", checks: { postgres: "ok" } });
  });

  it("returns problem+json for unknown routes, bad JSON and oversized bodies", async () => {
    const nf = await app.http.get("/v1/nope");
    expect(nf.status).toBe(404);
    expect(nf.type).toBe("application/problem+json");
    const bad = await app.http.post("/v1/auth/login").set("Content-Type", "application/json").send("{not json");
    expect(bad.status).toBe(400);
    expect(bad.body.code).toBe("invalid_json");
    const big = await app.http.post("/v1/auth/login").send({ email: "a@b.co", password: "x".repeat(200_000) });
    expect(big.status).toBe(413);
  });

  it("echoes a sane X-Request-Id and replaces a hostile one", async () => {
    const good = await app.http.get("/healthz").set("X-Request-Id", "abc-12345678");
    expect(good.headers["x-request-id"]).toBe("abc-12345678");
    const evil = await app.http.get("/healthz").set("X-Request-Id", "bad id <script>x</script>");
    expect(evil.headers["x-request-id"]).toMatch(/^[0-9a-f-]{36}$/);
  });

  it("sets security headers and hides the framework", async () => {
    const res = await app.http.get("/healthz");
    expect(res.headers["x-powered-by"]).toBeUndefined();
    expect(res.headers["x-content-type-options"]).toBe("nosniff");
    expect(res.headers["strict-transport-security"]).toBeDefined();
  });

  it("CORS: allows the configured origin with credentials and nobody else", async () => {
    const ok = await app.http.options("/v1/auth/login").set("Origin", "http://localhost:3000").set("Access-Control-Request-Method", "POST");
    expect(ok.headers["access-control-allow-origin"]).toBe("http://localhost:3000");
    expect(ok.headers["access-control-allow-credentials"]).toBe("true");
    const evil = await app.http.options("/v1/auth/login").set("Origin", "https://evil.example").set("Access-Control-Request-Method", "POST");
    expect(evil.headers["access-control-allow-origin"]).toBeUndefined();
  });

  it("never leaks internals on an unexpected error", async () => {
    const res = await app.http.post("/v1/auth/register").send({ email: "x".repeat(300) + "@b.co", password: PASSWORD, displayName: "A" });
    expect(res.status).toBe(422);
    expect(JSON.stringify(res.body)).not.toMatch(/stack|node_modules|SELECT|pg_/i);
  });
});

describe("housekeeping", () => {
  it("purgeExpired deletes only long-dead tokens and keeps recent and live ones", async () => {
    const u = await registerUser(app, "purge");
    const day = 86_400_000;
    const ago = (d: number) => new Date(Date.now() - d * day).toISOString();
    const mk = (over: Partial<typeof refreshTokens.$inferInsert>) => ({
      userId: u.id, familyId: crypto.randomUUID(), tokenHash: sha256(crypto.randomUUID()), expiresAt: ago(-30), ...over,
    });
    const [oldExpired, recentExpired, oldRevoked, live] = await db.insert(refreshTokens).values([
      mk({ expiresAt: ago(20) }),                       // expired 20 days ago -> delete
      mk({ expiresAt: ago(2) }),                        // expired 2 days ago  -> keep (reuse detection window)
      mk({ revokedAt: ago(20) }),                       // revoked 20 days ago -> delete
      mk({}),                                           // live                -> keep
    ]).returning({ id: refreshTokens.id });
    const deleted = await app.auth.purgeExpired(7);
    expect(deleted).toBeGreaterThanOrEqual(2);
    const left = new Set((await tokensOf(u.id)).map((r) => r.id));
    expect(left.has(oldExpired!.id)).toBe(false);
    expect(left.has(oldRevoked!.id)).toBe(false);
    expect(left.has(recentExpired!.id)).toBe(true);
    expect(left.has(live!.id)).toBe(true);
  });
});
