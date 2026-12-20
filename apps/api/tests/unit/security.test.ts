import { SignJWT } from "jose";
import { describe, expect, it } from "vitest";
import { createAccessTokenService } from "../../src/lib/accessToken";
import { sha256, randomToken } from "../../src/lib/crypto";
import { createPasswordHasher } from "../../src/lib/password";
import { parse } from "../../src/lib/validate";
import { ValidationError } from "../../src/lib/errors";
import { registerSchema } from "../../src/modules/auth/auth.schemas";

const SECRET = "unit-secret-unit-secret-unit-secret-1234";
const USER = "3f0c8a4e-6b6b-4f0e-9a38-0d0c0c0c0c0c";
const key = new TextEncoder().encode(SECRET);

describe("password hasher (argon2id)", () => {
  const hasher = createPasswordHasher({ memoryCost: 1024, timeCost: 1 });

  it("hashes with argon2id, salts every hash, and verifies", async () => {
    const a = await hasher.hash("correct horse battery");
    const b = await hasher.hash("correct horse battery");
    expect(a).toMatch(/^\$argon2id\$/);
    expect(a).not.toBe(b);
    expect(await hasher.verify(a, "correct horse battery")).toBe(true);
    expect(await hasher.verify(a, "wrong")).toBe(false);
  });

  it("never throws on a corrupt stored hash", async () => {
    expect(await hasher.verify("not-a-hash", "x")).toBe(false);
    expect(await hasher.verify("", "x")).toBe(false);
  });

  it("detects hashes made with weaker parameters", async () => {
    const weak = await createPasswordHasher({ memoryCost: 1024, timeCost: 1 }).hash("pw-pw-pw-pw");
    const strong = createPasswordHasher({ memoryCost: 4096, timeCost: 2 });
    expect(strong.needsRehash(weak)).toBe(true);
    expect(hasher.needsRehash(weak)).toBe(false);
  });
});

describe("access token (JWT HS256)", () => {
  const svc = createAccessTokenService({ secret: SECRET, ttlSeconds: 900 });

  it("round-trips the user id and reports the TTL", async () => {
    const { token, expiresIn } = await svc.sign(USER);
    expect(expiresIn).toBe(900);
    expect(await svc.verify(token)).toEqual({ userId: USER });
  });

  it("rejects a token signed with another secret", async () => {
    const other = createAccessTokenService({ secret: "x".repeat(40), ttlSeconds: 900 });
    const { token } = await other.sign(USER);
    await expect(svc.verify(token)).rejects.toMatchObject({ code: "invalid_token", status: 401 });
  });

  it("reports an expired token distinctly so clients know to refresh", async () => {
    const expired = await new SignJWT({}).setProtectedHeader({ alg: "HS256" }).setSubject(USER)
      .setIssuer("assay-api").setAudience("assay-web").setIssuedAt(1_000).setExpirationTime(2_000).sign(key);
    await expect(svc.verify(expired)).rejects.toMatchObject({ code: "token_expired" });
  });

  it("rejects wrong issuer, wrong audience, missing or non-uuid subject", async () => {
    const make = (iss: string, aud: string, sub?: string) => {
      const j = new SignJWT({}).setProtectedHeader({ alg: "HS256" }).setIssuer(iss).setAudience(aud).setIssuedAt().setExpirationTime("5m");
      if (sub) j.setSubject(sub);
      return j.sign(key);
    };
    for (const t of [await make("evil", "assay-web", USER), await make("assay-api", "evil", USER), await make("assay-api", "assay-web"), await make("assay-api", "assay-web", "not-a-uuid")]) {
      await expect(svc.verify(t)).rejects.toMatchObject({ code: "invalid_token" });
    }
  });

  it('rejects an unsigned "alg: none" token and other algorithms', async () => {
    const b64 = (o: object) => Buffer.from(JSON.stringify(o)).toString("base64url");
    const none = `${b64({ alg: "none", typ: "JWT" })}.${b64({ sub: USER, iss: "assay-api", aud: "assay-web", exp: 9_999_999_999 })}.`;
    await expect(svc.verify(none)).rejects.toMatchObject({ code: "invalid_token" });
    const hs512 = await new SignJWT({}).setProtectedHeader({ alg: "HS512" }).setSubject(USER).setIssuer("assay-api")
      .setAudience("assay-web").setIssuedAt().setExpirationTime("5m").sign(key);
    await expect(svc.verify(hs512)).rejects.toMatchObject({ code: "invalid_token" });
  });

  it("rejects garbage", async () => {
    for (const t of ["", "abc", "a.b.c", "x".repeat(5000)]) {
      await expect(svc.verify(t)).rejects.toMatchObject({ code: "invalid_token" });
    }
  });
});

describe("crypto helpers", () => {
  it("random tokens are 256-bit, URL-safe and unique", () => {
    const t = randomToken();
    expect(t).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(randomToken()).not.toBe(t);
  });
  it("sha256 matches a known vector", () => {
    expect(sha256("abc").toString("hex")).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  });
});

describe("validation never echoes submitted values", () => {
  it("lists fields and messages but not the password", () => {
    try {
      parse(registerSchema, { email: "nope", password: "short-pw", displayName: "", extra: 1 });
      throw new Error("should have thrown");
    } catch (err) {
      expect(err).toBeInstanceOf(ValidationError);
      const text = JSON.stringify((err as ValidationError).errors);
      expect(text).not.toContain("short-pw");
      expect(text).not.toContain("nope");
      expect((err as ValidationError).errors.map((e) => e.path)).toEqual(expect.arrayContaining(["email", "password", "displayName"]));
    }
  });
  it("normalises email to lowercase and trims it", () => {
    const v = parse(registerSchema, { email: "  Ada@Example.COM ", password: "a-long-enough-password", displayName: " Ada " });
    expect(v.email).toBe("ada@example.com");
    expect(v.displayName).toBe("Ada");
  });
  it("blocks very common passwords and passwords over 128 characters", () => {
    const base = { email: "a@b.co", displayName: "A" };
    expect(() => parse(registerSchema, { ...base, password: "password123" })).toThrow(ValidationError);
    expect(() => parse(registerSchema, { ...base, password: "x".repeat(129) })).toThrow(ValidationError);
    expect(parse(registerSchema, { ...base, password: "x".repeat(128) }).password).toHaveLength(128);
  });
});
