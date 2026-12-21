// Runs the REAL S3 adapter (AWS SDK v3, multipart upload) against s3rver, an in-process S3-compatible server.
// This proves our calls are valid S3. It is not MinIO itself; see docs/DAY4.md for the one live MinIO check.
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { PassThrough, Readable } from "node:stream";
import S3rver from "s3rver";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import pino from "pino";
import { loadUploadConfig } from "../../src/config/uploads";
import { closeDb } from "../../src/db/client";
import { createS3Storage, type S3Storage } from "../../src/lib/storage";
import { sweepTempObjects } from "../../src/modules/documents/documents.sweeper";
import { StorageUnavailableError } from "../../src/modules/documents/documents.errors";
import { pdf, sha256Hex } from "../helpers/files";
import { bearer, cleanupTestData, makeApp, registerUser } from "../helpers/testApp";
import { uploadEnv } from "../helpers/uploadEnv";

const PORT = 4598;
const ENDPOINT = `http://127.0.0.1:${PORT}`;
const settings = (bucket: string, endpoint = ENDPOINT) => ({
  endpoint, region: "us-east-1", bucket, accessKeyId: "S3RVER", secretAccessKey: "S3RVER", forcePathStyle: true,
});

let server: { run(): Promise<unknown>; close(): Promise<void> };
let dir: string;
let s3: S3Storage;

beforeAll(async () => {
  dir = await mkdtemp(path.join(os.tmpdir(), "s3rver-"));
  server = new S3rver({ port: PORT, address: "127.0.0.1", silent: true, directory: dir, configureBuckets: [{ name: "assay-test" }] });
  await server.run();
  s3 = createS3Storage(settings("assay-test"));
  await cleanupTestData();
});
afterAll(async () => {
  await server.close();
  await rm(dir, { recursive: true, force: true });
  await cleanupTestData();
  await closeDb();
});

const chunked = (buf: Buffer, size = 1_000_000) =>
  Readable.from((function* () { for (let i = 0; i < buf.length; i += size) yield buf.subarray(i, i + size); })());

describe("S3 adapter contract", () => {
  it("streams a multi-part object (12 MB) and copies, checks and removes it", async () => {
    const big = Buffer.alloc(12 * 1024 * 1024, 7);
    await s3.putStream("tmp/ws/big", chunked(big), { contentType: "application/pdf" });
    expect(await s3.exists("tmp/ws/big")).toBe(true);
    await s3.copy("tmp/ws/big", "documents/ws/big");
    expect(await s3.exists("documents/ws/big")).toBe(true);
    await s3.remove("tmp/ws/big");
    expect(await s3.exists("tmp/ws/big")).toBe(false);
    expect(await s3.exists("documents/ws/big")).toBe(true); // the copy is independent
    await s3.remove("documents/ws/big");
  }, 30_000);

  it("remove is idempotent and exists() is false for a missing key", async () => {
    await s3.remove("tmp/never/existed");
    await s3.remove("tmp/never/existed");
    expect(await s3.exists("tmp/never/existed")).toBe(false);
  });

  it("a body that fails midway stores nothing and rejects", async () => {
    const body = new PassThrough();
    const put = s3.putStream("tmp/ws/broken", body, { contentType: "text/plain" });
    body.write(Buffer.alloc(6 * 1024 * 1024, 1)); // enough to start a multipart upload
    setTimeout(() => body.destroy(new Error("client went away")), 50);
    await expect(put).rejects.toThrow();
    expect(await s3.exists("tmp/ws/broken")).toBe(false);
  }, 20_000);

  it("copying a missing source is reported as storage_unavailable (503)", async () => {
    await expect(s3.copy("tmp/missing", "documents/x")).rejects.toBeInstanceOf(StorageUnavailableError);
  });

  it("lists only keys under the prefix that are older than the cutoff", async () => {
    await s3.putStream("tmp/a/1", chunked(Buffer.from("one")), { contentType: "text/plain" });
    await s3.putStream("tmp/a/2", chunked(Buffer.from("two")), { contentType: "text/plain" });
    await s3.putStream("documents/a/3", chunked(Buffer.from("three")), { contentType: "text/plain" });
    const future = new Date(Date.now() + 60_000);
    const past = new Date(Date.now() - 3_600_000);
    expect((await s3.listOlderThan("tmp/", future, 100)).sort()).toEqual(["tmp/a/1", "tmp/a/2"]);
    expect(await s3.listOlderThan("tmp/", future, 1)).toHaveLength(1); // limit respected
    expect(await s3.listOlderThan("tmp/", past, 100)).toEqual([]); // nothing is that old
    for (const k of ["tmp/a/1", "tmp/a/2", "documents/a/3"]) await s3.remove(k);
  });

  it("ping works for a live bucket and fails with storage_unavailable for a missing bucket or a dead server", async () => {
    await expect(s3.ping()).resolves.toBeUndefined();
    await expect(createS3Storage(settings("no-such-bucket")).ping()).rejects.toBeInstanceOf(StorageUnavailableError);
    await expect(createS3Storage(settings("assay-test", "http://127.0.0.1:1")).ping()).rejects.toBeInstanceOf(StorageUnavailableError);
  }, 30_000);

  it("ensureBucket creates a missing bucket and is idempotent", async () => {
    const fresh = createS3Storage(settings("created-by-api"));
    await expect(fresh.ping()).rejects.toBeInstanceOf(StorageUnavailableError);
    await fresh.ensureBucket();
    await fresh.ensureBucket();
    await expect(fresh.ping()).resolves.toBeUndefined();
  });
});

describe("temp object sweeper", () => {
  it("removes stale temp objects and never touches documents", async () => {
    await s3.putStream("tmp/ws/stale", chunked(Buffer.from("stale")), { contentType: "text/plain" });
    await s3.putStream("documents/ws/keep", chunked(Buffer.from("keep")), { contentType: "text/plain" });
    const logger = pino({ level: "silent" });
    expect(await sweepTempObjects(s3, logger, { olderThanHours: 24 })).toBe(0); // fresh objects are left alone
    expect(await sweepTempObjects(s3, logger, { olderThanHours: -1 })).toBe(1); // negative age = everything counts as old
    expect(await s3.exists("tmp/ws/stale")).toBe(false);
    expect(await s3.exists("documents/ws/keep")).toBe(true);
    await s3.remove("documents/ws/keep");
  });
});

describe("full upload flow through the real S3 adapter", () => {
  it("uploads, dedupes, stores the exact bytes under the content-addressed key and reports ready", async () => {
    const app = makeApp({}, { uploads: { config: loadUploadConfig(uploadEnv), storage: s3 } });
    const owner = await registerUser(app, "s3");
    const ws = (await app.http.post("/v1/workspaces").set(bearer(owner)).send({ name: "S3 Space" })).body;
    const base = `/v1/workspaces/${ws.id}/documents`;
    const file = pdf("s3-flow", 300_000);

    const first = await app.http.post(base).set(bearer(owner)).attach("file", file, "flow.pdf");
    expect(first.status).toBe(202);
    const key = `documents/${ws.id}/${sha256Hex(file)}`;
    expect(await s3.exists(key)).toBe(true);
    expect(await s3.listOlderThan(`tmp/${ws.id}/`, new Date(Date.now() + 60_000), 10)).toEqual([]); // temp removed

    const again = await app.http.post(base).set(bearer(owner)).attach("file", file, "flow.pdf");
    expect([again.status, again.body.deduplicated]).toEqual([200, true]);

    expect((await app.http.get("/readyz")).body.checks).toEqual({ postgres: "ok", storage: "ok" });
    const tooBig = await app.http.post(base).set(bearer(owner)).attach("file", pdf("huge", 1024 * 1024 + 10), "huge.pdf");
    expect(tooBig.status).toBe(413);
    expect(await s3.listOlderThan(`tmp/${ws.id}/`, new Date(Date.now() + 60_000), 10)).toEqual([]); // aborted upload left nothing
  }, 30_000);
});
