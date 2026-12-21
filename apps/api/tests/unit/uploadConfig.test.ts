import { describe, expect, it } from "vitest";
import { loadOptionalUploadConfig, loadUploadConfig } from "../../src/config/uploads";

const base = {
  S3_BUCKET: "assay-docs", S3_ACCESS_KEY: "key-id", S3_SECRET_KEY: "secret-value-1234",
  EMBEDDING_PROVIDER: "prov", EMBEDDING_MODEL: "model-x",
};

describe("upload configuration", () => {
  it("applies defaults", () => {
    const c = loadUploadConfig(base);
    expect(c.MAX_UPLOAD_MB).toBe(25);
    expect(c.maxUploadBytes).toBe(25 * 1024 * 1024);
    expect(c.DEFAULT_CHUNK_SIZE).toBe(512);
    expect(c.DEFAULT_CHUNK_OVERLAP).toBe(64);
    expect(c.S3_REGION).toBe("us-east-1");
    expect(c.S3_CREATE_BUCKET).toBe(false);
    expect(c.S3_FORCE_PATH_STYLE).toBe(false); // real S3 by default
  });
  it("uses path-style addressing automatically when an endpoint (MinIO) is set", () => {
    expect(loadUploadConfig({ ...base, S3_ENDPOINT: "http://localhost:9000" }).S3_FORCE_PATH_STYLE).toBe(true);
    expect(loadUploadConfig({ ...base, S3_ENDPOINT: "http://localhost:9000", S3_FORCE_PATH_STYLE: "false" }).S3_FORCE_PATH_STYLE).toBe(false);
  });
  it("fails fast naming the variables, never printing secret values", () => {
    let msg = "";
    try { loadUploadConfig({ S3_SECRET_KEY: "super-secret-should-not-print" }); } catch (e) { msg = (e as Error).message; }
    for (const v of ["S3_BUCKET", "S3_ACCESS_KEY", "EMBEDDING_PROVIDER", "EMBEDDING_MODEL"]) expect(msg).toContain(v);
    expect(msg).not.toContain("super-secret-should-not-print");
  });
  it("validates bounds and chunk overlap", () => {
    expect(() => loadUploadConfig({ ...base, MAX_UPLOAD_MB: "0" })).toThrow();
    expect(() => loadUploadConfig({ ...base, MAX_UPLOAD_MB: "101" })).toThrow();
    expect(() => loadUploadConfig({ ...base, DEFAULT_CHUNK_SIZE: "100", DEFAULT_CHUNK_OVERLAP: "100" })).toThrow(/smaller/);
    expect(() => loadUploadConfig({ ...base, S3_ENDPOINT: "not a url" })).toThrow();
  });
});

describe("optional upload configuration", () => {
  it("scenario 1: no upload variable set -> null (uploads off)", () => {
    expect(loadOptionalUploadConfig({})).toBeNull();
    expect(loadOptionalUploadConfig({ NODE_ENV: "test", DATABASE_URL: "postgres://x" })).toBeNull(); // unrelated vars ignored
  });
  it("blank values count as not set (KEY= lines in a .env file)", () => {
    expect(loadOptionalUploadConfig({ S3_BUCKET: "", S3_ENDPOINT: "  ", EMBEDDING_MODEL: "" })).toBeNull();
    expect(loadOptionalUploadConfig({ ...base, S3_ENDPOINT: "" })?.S3_ENDPOINT).toBeUndefined();
  });
  it("scenario 2: partial config fails naming the missing variables, never the values", () => {
    let msg = "";
    try { loadOptionalUploadConfig({ S3_SECRET_KEY: "super-secret-should-not-print", S3_BUCKET: "bucket-name-x" }); } catch (e) { msg = (e as Error).message; }
    expect(msg).toMatch(/missing: S3_ACCESS_KEY, EMBEDDING_PROVIDER, EMBEDDING_MODEL/);
    expect(msg.split("\n").find((l) => l.includes("missing:"))).not.toContain("S3_BUCKET"); // present, so not listed as missing
    expect(msg).not.toContain("super-secret-should-not-print");
    expect(msg).not.toContain("bucket-name-x");
  });
  it("scenario 2b: a single optional setting alone is also partial, not silently ignored", () => {
    expect(() => loadOptionalUploadConfig({ MAX_UPLOAD_MB: "10" })).toThrow(/missing: S3_BUCKET/);
  });
  it("scenario 3: complete config -> validated config", () => {
    const c = loadOptionalUploadConfig({ ...base, MAX_UPLOAD_MB: "5" });
    expect(c?.S3_BUCKET).toBe("assay-docs");
    expect(c?.maxUploadBytes).toBe(5 * 1024 * 1024);
  });
  it("a complete but invalid config still fails with the validation message", () => {
    expect(() => loadOptionalUploadConfig({ ...base, MAX_UPLOAD_MB: "500" })).toThrow(/MAX_UPLOAD_MB/);
  });
});
