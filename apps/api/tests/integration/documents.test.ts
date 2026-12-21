import { and, count, eq } from "drizzle-orm";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { loadUploadConfig } from "../../src/config/uploads";
import { closeDb, db } from "../../src/db/client";
import { auditLog, documentIndexStatus, documents, indexConfigs, jobs } from "../../src/db/schema";
import { withTenant } from "../../src/db/withTenant";
import { docx, pdf, sha256Hex, text, uniqueText } from "../helpers/files";
import { MemoryStorage } from "../helpers/memoryStorage";
import { uploadEnv } from "../helpers/uploadEnv";
import { bearer, cleanupTestData, makeApp, registerUser, type TestApp, type TestUser } from "../helpers/testApp";

let storage: MemoryStorage;
let app: TestApp;

beforeAll(async () => {
  await cleanupTestData();
  storage = new MemoryStorage();
  app = makeApp({}, { uploads: { config: loadUploadConfig(uploadEnv), storage } });
});
afterAll(async () => {
  await cleanupTestData();
  await closeDb();
});

/** Owner + workspace, plus optional extra members. */
async function workspace(roles: Array<"admin" | "member" | "viewer"> = []) {
  const owner = await registerUser(app, "own");
  const ws = (await app.http.post("/v1/workspaces").set(bearer(owner)).send({ name: "Docs Space" })).body;
  const members: Record<string, TestUser> = {};
  for (const role of roles) {
    const u = await registerUser(app, role.slice(0, 3));
    await app.http.post(`/v1/workspaces/${ws.id}/members`).set(bearer(owner)).send({ email: u.email, role });
    members[role] = u;
  }
  return { owner, ws, members, base: `/v1/workspaces/${ws.id}/documents` };
}

const upload = (base: string, u: TestUser, buf: Buffer, filename: string, contentType?: string) =>
  app.http.post(base).set(bearer(u)).attach("file", buf, contentType ? { filename, contentType } : filename);

const docRows = (wsId: string) => withTenant(wsId, (tx) => tx.select().from(documents).where(eq(documents.workspaceId, wsId)));
const jobRows = (wsId: string) => db.select().from(jobs).where(eq(jobs.workspaceId, wsId));
const audit = (wsId: string) => withTenant(wsId, (tx) => tx.select().from(auditLog).where(eq(auditLog.workspaceId, wsId)).orderBy(auditLog.id));
const finalKeys = () => storage.keys("documents/");
const tempKeys = () => storage.keys("tmp/");

describe("uploading a new document", () => {
  it("stores it content-addressed, records it, queues ONE ingestion job and audits it", async () => {
    const { owner, ws, base } = await workspace();
    const file = pdf("first", 4096);
    const res = await upload(base, owner, file, "Quarterly Report.pdf", "application/octet-stream");

    expect(res.status).toBe(202);
    expect(res.body.deduplicated).toBe(false);
    expect(res.body.document).toMatchObject({
      filename: "Quarterly Report.pdf",
      mimeType: "application/pdf", // derived from the verified type, not the client header
      sizeBytes: file.length,
      contentSha256: sha256Hex(file),
      status: "uploaded",
    });
    expect(res.body.document.storageKey).toBeUndefined(); // internal detail never exposed
    expect(res.body.job).toMatchObject({ status: "queued" });

    const key = `documents/${ws.id}/${sha256Hex(file)}`;
    expect(storage.objects.get(key)!.data.equals(file)).toBe(true);
    expect(storage.objects.get(key)!.contentType).toBe("application/pdf");
    expect(tempKeys()).toEqual([]); // temp object removed

    const [row] = await docRows(ws.id);
    expect(row).toMatchObject({ storageKey: key, uploadedBy: owner.id, status: "uploaded" });

    const j = await jobRows(ws.id);
    expect(j).toHaveLength(1);
    expect(j[0]).toMatchObject({ id: res.body.job.id, type: "ingest_document", status: "queued", dedupeKey: expect.stringMatching(/^ingest:/) });
    expect(j[0]!.payload).toMatchObject({ workspaceId: ws.id, documentId: row!.id, reason: "upload" });

    const [cfg] = await withTenant(ws.id, (tx) => tx.select().from(indexConfigs).where(eq(indexConfigs.workspaceId, ws.id)));
    expect(cfg).toMatchObject({ isDefault: true, embeddingProvider: "test-provider", embeddingModel: "test-model", chunkSize: 512, chunkOverlap: 64, embeddingDim: 768 });
    const [status] = await withTenant(ws.id, (tx) => tx.select().from(documentIndexStatus).where(eq(documentIndexStatus.documentId, row!.id)));
    expect(status).toMatchObject({ indexConfigId: cfg!.id, status: "queued" });
    expect(j[0]!.dedupeKey).toBe(`ingest:${row!.id}:${cfg!.id}`);

    expect((await audit(ws.id)).map((a) => a.action)).toEqual(["workspace.create", "document.upload"]);
  });

  it.each([
    ["pdf", () => pdf("t1"), "a.pdf", "application/pdf"],
    ["docx", () => docx("t2"), "a.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
    ["markdown", () => text("# Hi\n\ntext t3"), "a.md", "text/markdown"],
    ["plain text", () => text("hello t4"), "a.TXT", "text/plain"],
  ])("accepts %s", async (_n, make, name, mime) => {
    const { owner, base } = await workspace();
    const res = await upload(base, owner, make(), name);
    expect(res.status).toBe(202);
    expect(res.body.document.mimeType).toBe(mime);
  });

  it("keeps non-ASCII file names intact", async () => {
    const { owner, base } = await workspace();
    const res = await upload(base, owner, uniqueText(), "résumé 日本語.md");
    expect(res.body.document.filename).toBe("résumé 日本語.md");
  });

  it("sanitises a path-traversal file name; the storage key never contains user input", async () => {
    const { owner, ws, base } = await workspace();
    const res = await upload(base, owner, uniqueText(), "../../../etc/passwd.txt");
    expect(res.status).toBe(202);
    expect(res.body.document.filename).toBe("passwd.txt");
    const [row] = await docRows(ws.id);
    expect(row!.storageKey).toMatch(new RegExp(`^documents/${ws.id}/[0-9a-f]{64}$`));
  });
});

describe("deduplication (acceptance criterion A1)", () => {
  it("re-uploading identical bytes returns the SAME document, creates no second job, even under another name", async () => {
    const { owner, ws, base } = await workspace();
    const file = pdf("dup", 1000);
    const first = await upload(base, owner, file, "original.pdf");
    const again = await upload(base, owner, file, "original.pdf");
    const renamed = await upload(base, owner, file, "other-name.pdf");

    expect(first.status).toBe(202);
    for (const r of [again, renamed]) {
      expect(r.status).toBe(200);
      expect(r.body.deduplicated).toBe(true);
      expect(r.body.document.id).toBe(first.body.document.id);
      expect(r.body.document.filename).toBe("original.pdf");
      expect(r.body.job).toBeNull();
    }
    expect(await docRows(ws.id)).toHaveLength(1);
    expect(await jobRows(ws.id)).toHaveLength(1);
    expect(tempKeys()).toEqual([]);
  });

  it("100 CONCURRENT uploads of the same file create exactly 1 document and 1 ingestion", async () => {
    const { owner, ws, base } = await workspace();
    const file = pdf("race", 20_000);
    const results = await Promise.all(Array.from({ length: 100 }, () => upload(base, owner, file, "race.pdf")));

    const codes = results.map((r) => r.status);
    expect(codes.filter((c) => c === 202)).toHaveLength(1);
    expect(codes.filter((c) => c === 200)).toHaveLength(99);
    expect(new Set(results.map((r) => r.body.document.id)).size).toBe(1);

    expect(await docRows(ws.id)).toHaveLength(1);
    expect(await jobRows(ws.id)).toHaveLength(1);
    const statuses = await withTenant(ws.id, (tx) => tx.select({ n: count() }).from(documentIndexStatus).where(eq(documentIndexStatus.workspaceId, ws.id)));
    expect(statuses[0]!.n).toBe(1);
    expect((await audit(ws.id)).filter((a) => a.action === "document.upload")).toHaveLength(1);
    expect(finalKeys().filter((k) => k.includes(ws.id))).toHaveLength(1);
    expect(tempKeys()).toEqual([]);
  }, 60_000);

  it("10 concurrent DIFFERENT files create 10 documents, 10 jobs and one default index recipe", async () => {
    const { owner, ws, base } = await workspace();
    const results = await Promise.all(Array.from({ length: 10 }, (_v, i) => upload(base, owner, pdf(`distinct-${i}`), `f${i}.pdf`)));
    expect(results.every((r) => r.status === 202)).toBe(true);
    expect(await docRows(ws.id)).toHaveLength(10);
    expect(await jobRows(ws.id)).toHaveLength(10);
    const cfgs = await withTenant(ws.id, (tx) => tx.select().from(indexConfigs).where(eq(indexConfigs.workspaceId, ws.id)));
    expect(cfgs).toHaveLength(1);
  }, 60_000);

  it("the same file in two workspaces is two independent documents", async () => {
    const a = await workspace();
    const b = await workspace();
    const file = pdf("shared", 500);
    const ra = await upload(a.base, a.owner, file, "x.pdf");
    const rb = await upload(b.base, b.owner, file, "x.pdf");
    expect([ra.status, rb.status]).toEqual([202, 202]);
    expect(ra.body.document.id).not.toBe(rb.body.document.id);
    expect(storage.objects.has(`documents/${a.ws.id}/${sha256Hex(file)}`)).toBe(true);
    expect(storage.objects.has(`documents/${b.ws.id}/${sha256Hex(file)}`)).toBe(true);
  });
});

describe("rejecting bad uploads (nothing may be left behind)", () => {
  const nothingLeft = async (wsId: string) => {
    expect(await docRows(wsId)).toHaveLength(0);
    expect(await jobRows(wsId)).toHaveLength(0);
    expect(tempKeys()).toEqual([]);
    expect(finalKeys().filter((k) => k.includes(wsId))).toEqual([]);
  };

  const rejections = [
    { name: "extension not allowed", make: () => text("print('hi')"), filename: "script.py", status: 415, code: "unsupported_file_type" },
    { name: "executable extension", make: () => Buffer.from("MZ\x90\x00"), filename: "setup.exe", status: 415, code: "unsupported_file_type" },
    { name: "double extension trick", make: () => pdf(), filename: "invoice.pdf.exe", status: 415, code: "unsupported_file_type" },
    { name: "no extension", make: () => pdf(), filename: "README", status: 415, code: "unsupported_file_type" },
    { name: "text renamed to .pdf", make: () => text("just text, not a pdf"), filename: "fake.pdf", status: 415, code: "content_mismatch" },
    { name: "executable renamed to .pdf", make: () => Buffer.concat([Buffer.from("MZ\x90\x00\x03"), Buffer.alloc(300)]), filename: "fake.pdf", status: 415, code: "content_mismatch" },
    { name: "plain zip renamed to .docx", make: () => Buffer.concat([Buffer.from([0x50, 0x4b, 0x03, 0x04]), Buffer.from("not-office.bin")]), filename: "fake.docx", status: 415, code: "content_mismatch" },
    { name: "binary renamed to .txt", make: () => Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x00, 0x00, 0x1a]), filename: "image.txt", status: 415, code: "content_mismatch" },
    { name: "invalid UTF-8 as .md", make: () => Buffer.from([0xff, 0xfe, 0xfa, 0xfb]), filename: "bad.md", status: 415, code: "content_mismatch" },
    { name: "empty text file", make: () => Buffer.alloc(0), filename: "empty.txt", status: 422, code: "empty_file" },
  ];
  it.each(rejections)("$name -> $status $code", async ({ make, filename, status, code }) => {
    const { owner, ws, base } = await workspace();
    const res = await upload(base, owner, make(), filename);
    expect(res.status).toBe(status);
    expect(res.body.code).toBe(code);
    expect(res.type).toBe("application/problem+json");
    await nothingLeft(ws.id);
  });

  it("a file over the limit is refused with 413 and never stored", async () => {
    const { owner, ws, base } = await workspace();
    const res = await upload(base, owner, pdf("big", 1024 * 1024 + 500), "big.pdf"); // limit is 1 MB in tests
    expect(res.status).toBe(413);
    expect(res.body.code).toBe("payload_too_large");
    await nothingLeft(ws.id);
  });

  it("a file of exactly the limit is accepted", async () => {
    const { owner, base } = await workspace();
    const head = pdf("edge");
    const exact = Buffer.concat([head, Buffer.alloc(1024 * 1024 - head.length, 0x20)]);
    expect(exact.length).toBe(1024 * 1024);
    expect((await upload(base, owner, exact, "edge.pdf")).status).toBe(202);
  });

  it("422 when no file, a wrong field name, or two files are sent", async () => {
    const { owner, ws, base } = await workspace();
    const none = await app.http.post(base).set(bearer(owner)).field("note", "hello");
    expect([none.status, none.body.code]).toEqual([422, "file_required"]);
    const wrongField = await app.http.post(base).set(bearer(owner)).attach("document", pdf("w"), "a.pdf");
    expect([wrongField.status, wrongField.body.code]).toEqual([422, "unexpected_field"]);
    const two = await app.http.post(base).set(bearer(owner)).attach("file", pdf("t1"), "a.pdf").attach("file", pdf("t2"), "b.pdf");
    expect([two.status, two.body.code]).toEqual([422, "too_many_files"]);
    await nothingLeft(ws.id);
  });

  it("415 when the request is not multipart", async () => {
    const { owner, base } = await workspace();
    const res = await app.http.post(base).set(bearer(owner)).send({ file: "nope" });
    expect([res.status, res.body.code]).toEqual([415, "unsupported_media_type"]);
  });

  it("a connection dropped mid-upload leaves no temp object and no document", async () => {
    const { owner, ws, base } = await workspace();
    const server = app.app.listen(0);
    const port = (server.address() as AddressInfo).port;
    const boundary = "----assaytest";
    await new Promise<void>((resolve) => {
      const req = http.request({ port, method: "POST", path: base, headers: { Authorization: `Bearer ${owner.accessToken}`, "Content-Type": `multipart/form-data; boundary=${boundary}` } });
      req.on("error", () => resolve());
      req.write(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="cut.pdf"\r\nContent-Type: application/pdf\r\n\r\n%PDF-1.7\n${"x".repeat(50_000)}`);
      setTimeout(() => { req.destroy(); resolve(); }, 150); // hang up before the closing boundary
    });
    await new Promise((r) => setTimeout(r, 300));
    server.close();
    await nothingLeft(ws.id);
  });
});

describe("access control", () => {
  it("viewers cannot upload or delete (403) but can read; members can write; strangers get 404; anonymous 401", async () => {
    const { owner, ws, members, base } = await workspace(["viewer", "member"]);
    const stranger = await registerUser(app, "str");
    const file = pdf("rbac", 100);

    expect((await upload(base, members["viewer"]!, file, "a.pdf")).status).toBe(403);
    expect((await upload(base, stranger, file, "a.pdf")).status).toBe(404);
    expect((await app.http.post(base).attach("file", file, "a.pdf")).status).toBe(401);
    const ok = await upload(base, members["member"]!, file, "a.pdf");
    expect(ok.status).toBe(202);
    const id = ok.body.document.id;

    expect((await app.http.get(base).set(bearer(members["viewer"]!))).status).toBe(200);
    expect((await app.http.get(`${base}/${id}`).set(bearer(members["viewer"]!))).status).toBe(200);
    expect((await app.http.delete(`${base}/${id}`).set(bearer(members["viewer"]!))).status).toBe(403);
    expect((await app.http.post(`${base}/${id}/reindex`).set(bearer(members["viewer"]!))).status).toBe(403);
    expect((await app.http.get(base).set(bearer(stranger))).status).toBe(404);
    expect((await docRows(ws.id)).length).toBe(1);
    void owner;
  });

  it("another workspace's document id is a 404, never a leak", async () => {
    const a = await workspace();
    const b = await workspace();
    const up = await upload(a.base, a.owner, pdf("secret"), "s.pdf");
    const id = up.body.document.id;
    expect((await app.http.get(`${b.base}/${id}`).set(bearer(b.owner))).status).toBe(404);
    expect((await app.http.delete(`${b.base}/${id}`).set(bearer(b.owner))).status).toBe(404);
    expect((await app.http.post(`${b.base}/${id}/reindex`).set(bearer(b.owner))).status).toBe(404);
    expect((await app.http.get(`${b.base}`).set(bearer(b.owner))).body.documents).toEqual([]);
  });
});

describe("rate limiting", () => {
  it("limits uploads per user and counts only permitted attempts", async () => {
    const limited = makeApp(
      { RATE_LIMIT_ENABLED: "true" },
      { uploads: { config: loadUploadConfig({ ...uploadEnv, RATE_LIMIT_UPLOAD_PER_MIN: "3" }), storage: new MemoryStorage() } },
    );
    const owner = await registerUser(limited, "rl");
    const ws = (await limited.http.post("/v1/workspaces").set(bearer(owner)).send({ name: "Rate Space" })).body;
    const path = `/v1/workspaces/${ws.id}/documents`;
    const codes: number[] = [];
    for (let i = 0; i < 5; i++) codes.push((await limited.http.post(path).set(bearer(owner)).attach("file", pdf(`rl${i}`), `f${i}.pdf`)).status);
    expect(codes).toEqual([202, 202, 202, 429, 429]);
    expect((await limited.http.get(path).set(bearer(owner))).status).toBe(200); // reading is not limited
  });
});

describe("failure handling", () => {
  it("storage outage: 503, nothing in the database, temp object removed", async () => {
    const { owner, ws, base } = await workspace();
    storage.failCopy = true;
    try {
      const res = await upload(base, owner, pdf("outage"), "o.pdf");
      expect(res.status).toBe(503);
      expect(res.body.code).toBe("storage_unavailable");
      expect(JSON.stringify(res.body)).not.toMatch(/simulated|stack/);
    } finally {
      storage.failCopy = false;
    }
    expect(await docRows(ws.id)).toHaveLength(0);
    expect(await jobRows(ws.id)).toHaveLength(0);
    expect(tempKeys()).toEqual([]);
    // and the same upload works once storage is back
    expect((await upload(base, owner, pdf("outage"), "o.pdf")).status).toBe(202);
  });

  it("a database failure rolls back document, status, job and audit together", async () => {
    // A recipe the database rejects (overlap >= size) makes the transaction fail AFTER the document insert.
    const broken = { ...loadUploadConfig(uploadEnv), DEFAULT_CHUNK_SIZE: 100, DEFAULT_CHUNK_OVERLAP: 100 };
    const bad = makeApp({}, { uploads: { config: broken, storage } });
    const owner = await registerUser(bad, "dbf");
    const ws = (await bad.http.post("/v1/workspaces").set(bearer(owner)).send({ name: "Broken Space" })).body;
    const res = await bad.http.post(`/v1/workspaces/${ws.id}/documents`).set(bearer(owner)).attach("file", pdf("rollback"), "r.pdf");
    expect(res.status).toBe(500);
    expect(res.body.code).toBe("internal_error");
    expect(await docRows(ws.id)).toHaveLength(0);
    expect(await jobRows(ws.id)).toHaveLength(0);
    expect((await audit(ws.id)).map((a) => a.action)).toEqual(["workspace.create"]);
    expect(tempKeys()).toEqual([]);
  });
});

describe("listing and reading", () => {
  it("pages through documents newest-first with a stable cursor", async () => {
    const { owner, base } = await workspace();
    const ids: string[] = [];
    for (let i = 0; i < 5; i++) ids.push((await upload(base, owner, pdf(`page-${i}`), `p${i}.pdf`)).body.document.id);

    const seen: string[] = [];
    let cursor: string | null = null;
    let pages = 0;
    do {
      const url: string = `${base}?limit=2${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""}`;
      const res = await app.http.get(url).set(bearer(owner));
      expect(res.status).toBe(200);
      seen.push(...res.body.documents.map((d: { id: string }) => d.id));
      cursor = res.body.nextCursor;
      pages++;
    } while (cursor && pages < 10);
    expect(pages).toBe(3);
    expect(seen).toEqual([...ids].reverse());
  });

  it("validates query parameters", async () => {
    const { owner, base } = await workspace();
    for (const q of ["limit=0", "limit=101", "limit=abc", "cursor=%%%", "cursor=bm90LWpzb24", "status=weird", "unknown=1"]) {
      expect((await app.http.get(`${base}?${q}`).set(bearer(owner))).status, q).toBe(422);
    }
  });

  it("filters by status", async () => {
    const { owner, ws, base } = await workspace();
    const a = (await upload(base, owner, pdf("s1"), "a.pdf")).body.document.id;
    await upload(base, owner, pdf("s2"), "b.pdf");
    await withTenant(ws.id, (tx) => tx.update(documents).set({ status: "ready" }).where(eq(documents.id, a)));
    const ready = await app.http.get(`${base}?status=ready`).set(bearer(owner));
    expect(ready.body.documents.map((d: { id: string }) => d.id)).toEqual([a]);
  });

  it("GET one returns the per-recipe index status; unknown or malformed ids fail cleanly", async () => {
    const { owner, base } = await workspace();
    const id = (await upload(base, owner, pdf("one"), "one.pdf")).body.document.id;
    const res = await app.http.get(`${base}/${id}`).set(bearer(owner));
    expect(res.body.indexes).toEqual([expect.objectContaining({ status: "queued", chunkCount: 0 })]);
    expect((await app.http.get(`${base}/00000000-0000-4000-8000-000000000000`).set(bearer(owner))).status).toBe(404);
    expect((await app.http.get(`${base}/not-a-uuid`).set(bearer(owner))).status).toBe(422);
  });
});

describe("deleting", () => {
  it("soft-deletes, cancels the queued job, keeps the bytes, and allows a fresh re-upload", async () => {
    const { owner, ws, base } = await workspace();
    const file = pdf("del", 300);
    const first = await upload(base, owner, file, "d.pdf");
    const id = first.body.document.id;

    expect((await app.http.delete(`${base}/${id}`).set(bearer(owner))).status).toBe(204);
    expect((await app.http.get(`${base}/${id}`).set(bearer(owner))).status).toBe(404);
    expect((await app.http.get(base).set(bearer(owner))).body.documents).toEqual([]);
    expect((await app.http.delete(`${base}/${id}`).set(bearer(owner))).status).toBe(404); // already gone

    const [job] = await jobRows(ws.id);
    expect(job).toMatchObject({ status: "canceled" });
    expect(job!.finishedAt).not.toBeNull();
    expect(storage.objects.has(`documents/${ws.id}/${sha256Hex(file)}`)).toBe(true); // retention job purges later

    const again = await upload(base, owner, file, "d.pdf");
    expect(again.status).toBe(202); // not a duplicate of a deleted document
    expect(again.body.document.id).not.toBe(id);
    expect(await jobRows(ws.id)).toHaveLength(2);
    expect((await audit(ws.id)).map((a) => a.action)).toEqual(["workspace.create", "document.upload", "document.delete", "document.upload"]);
  });
});

describe("reindexing", () => {
  it("reuses the active job; after it finishes, queues a new one and resets the index status", async () => {
    const { owner, ws, base } = await workspace();
    const up = await upload(base, owner, pdf("re"), "re.pdf");
    const id = up.body.document.id;

    const busy = await app.http.post(`${base}/${id}/reindex`).set(bearer(owner));
    expect(busy.status).toBe(202);
    expect(busy.body).toMatchObject({ alreadyQueued: true, job: { id: up.body.job.id } });
    expect(await jobRows(ws.id)).toHaveLength(1);

    await db.update(jobs).set({ status: "succeeded", finishedAt: new Date().toISOString() }).where(eq(jobs.id, up.body.job.id));
    await withTenant(ws.id, (tx) => tx.update(documentIndexStatus).set({ status: "ready", chunkCount: 9 }).where(eq(documentIndexStatus.documentId, id)));

    const fresh = await app.http.post(`${base}/${id}/reindex`).set(bearer(owner));
    expect(fresh.body.alreadyQueued).toBe(false);
    expect(fresh.body.job.id).not.toBe(up.body.job.id);
    const [status] = await withTenant(ws.id, (tx) => tx.select().from(documentIndexStatus).where(eq(documentIndexStatus.documentId, id)));
    expect(status!.status).toBe("queued");
    expect((await jobRows(ws.id)).filter((j) => j.status === "queued")).toHaveLength(1);
  });

  it("404 for a deleted document", async () => {
    const { owner, base } = await workspace();
    const id = (await upload(base, owner, pdf("gone"), "g.pdf")).body.document.id;
    await app.http.delete(`${base}/${id}`).set(bearer(owner));
    expect((await app.http.post(`${base}/${id}/reindex`).set(bearer(owner))).status).toBe(404);
  });
});

describe("job progress endpoint", () => {
  it("returns the job to workspace members and hides it from everyone else", async () => {
    const a = await workspace(["viewer"]);
    const b = await workspace();
    const up = await upload(a.base, a.owner, pdf("job"), "j.pdf");
    const jobId = up.body.job.id;
    const url = (wsId: string, id: string) => `/v1/workspaces/${wsId}/jobs/${id}`;

    const ok = await app.http.get(url(a.ws.id, jobId)).set(bearer(a.members["viewer"]!));
    expect(ok.status).toBe(200);
    expect(ok.body).toMatchObject({ id: jobId, type: "ingest_document", status: "queued", attempts: 0, maxAttempts: 5, lastError: null, finishedAt: null });
    expect(ok.body.payload).toBeUndefined();

    // `jobs` is NOT protected by row-level security, so this explicit check is the only guard:
    expect((await app.http.get(url(b.ws.id, jobId)).set(bearer(b.owner))).status).toBe(404); // right user, wrong workspace
    expect((await app.http.get(url(a.ws.id, jobId)).set(bearer(b.owner))).status).toBe(404); // not a member
    expect((await app.http.get(url(a.ws.id, "not-a-uuid")).set(bearer(a.owner))).status).toBe(422);
    expect((await app.http.get(url(a.ws.id, jobId))).status).toBe(401);
  });
});

describe("readiness and wiring", () => {
  it("/readyz includes storage and reports 503 when it is down", async () => {
    expect((await app.http.get("/readyz")).body).toMatchObject({ status: "ready", checks: { postgres: "ok", storage: "ok" } });
    storage.failPing = true;
    try {
      const res = await app.http.get("/readyz");
      expect(res.status).toBe(503);
      expect(res.body.checks).toEqual({ postgres: "ok", storage: "down" });
    } finally {
      storage.failPing = false;
    }
  });

  it("an app built without uploads (Day 3 style) does not expose the document routes", async () => {
    const plain = makeApp();
    const u = await registerUser(plain, "plain");
    const ws = (await plain.http.post("/v1/workspaces").set(bearer(u)).send({ name: "Plain Space" })).body;
    expect((await plain.http.get(`/v1/workspaces/${ws.id}/documents`).set(bearer(u))).status).toBe(404);
    expect((await plain.http.get(`/v1/workspaces/${ws.id}`).set(bearer(u))).status).toBe(200); // workspaces unaffected
    expect((await plain.http.get("/readyz")).body.checks).toEqual({ postgres: "ok" });
  });
});

// keep `and` import used for clarity in future queries
void and;
