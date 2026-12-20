import { describe, expect, it } from "vitest";
import { loadConfig } from "../../src/config/env";
import { slugify } from "../../src/modules/workspaces/workspaces.service";

const base = { DATABASE_URL: "postgresql://u:p@h/db", JWT_ACCESS_SECRET: "s".repeat(32) };

describe("config", () => {
  it("applies safe defaults", () => {
    const c = loadConfig({ ...base });
    expect(c.PORT).toBe(4000);
    expect(c.JWT_ACCESS_TTL).toBe(900);
    expect(c.REFRESH_TTL_DAYS).toBe(30);
    expect(c.COOKIE_SECURE).toBe(false);
    expect(c.RATE_LIMIT_ENABLED).toBe(true);
    expect(c.ARGON2_MEMORY_KIB).toBe(19_456);
  });
  it("makes cookies Secure in production unless overridden", () => {
    expect(loadConfig({ ...base, NODE_ENV: "production" }).COOKIE_SECURE).toBe(true);
    expect(loadConfig({ ...base, NODE_ENV: "production", COOKIE_SECURE: "false" }).COOKIE_SECURE).toBe(false);
  });
  it("fails fast on a short secret or missing database url, without printing values", () => {
    const secret = "too-short-secret-value";
    let msg = "";
    try { loadConfig({ DATABASE_URL: "x", JWT_ACCESS_SECRET: secret }); } catch (e) { msg = String((e as Error).message); }
    expect(msg).toMatch(/JWT_ACCESS_SECRET/);
    expect(msg).not.toContain(secret);
    expect(() => loadConfig({ JWT_ACCESS_SECRET: "s".repeat(32) })).toThrow(/DATABASE_URL/);
  });
  it("refuses a wildcard CORS origin and parses a list", () => {
    expect(() => loadConfig({ ...base, CORS_ORIGINS: "*" })).toThrow(/wildcard/);
    expect(loadConfig({ ...base, CORS_ORIGINS: "http://a.com, https://b.com" }).CORS_ORIGINS).toEqual(["http://a.com", "https://b.com"]);
  });
  it("bounds numeric settings", () => {
    expect(() => loadConfig({ ...base, JWT_ACCESS_TTL: "99999" })).toThrow();
    expect(() => loadConfig({ ...base, PORT: "0" })).toThrow();
  });
});

describe("slugify", () => {
  it.each([
    ["My Team", "my-team"],
    ["  Café   Münch  ", "cafe-munch"],
    ["Acme, Inc. (EU)", "acme-inc-eu"],
  ])("%s -> %s", (input, out) => expect(slugify(input)).toBe(out));
  it("always yields at least 3 valid characters", () => {
    for (const n of ["!!", "日本語", "a", "--"]) expect(slugify(n)).toMatch(/^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$/);
  });
  it("caps the length", () => expect(slugify("x".repeat(200)).length).toBeLessThanOrEqual(32));
});
