import { createHash, randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { loadUploadConfig } from "../../src/config/uploads";
import { withTenant } from "../../src/db/withTenant";
import { MemoryStorage } from "./memoryStorage";
import { uploadEnv } from "./uploadEnv";
import { bearer, makeApp, registerUser, type TestApp, type TestUser } from "./testApp";

export const FULL_CHECKLIST = { questionClear: true, answerCorrect: true, evidenceValid: true, typeCorrect: true };
export const UNANSWERABLE_CHECKLIST = { questionClear: true, genuinelyUnanswerable: true, typeCorrect: true };

export interface SeededDoc { id: string; text: string; key: string }
export interface SeedCase { id: string; datasetId: string }

/** One app, one workspace with owner/admin/member/viewer, helpers to seed documents, datasets and candidate cases. */
export async function evalWorld() {
  const storage = new MemoryStorage();
  const app: TestApp = makeApp({}, { uploads: { config: loadUploadConfig(uploadEnv), storage } });
  const owner = await registerUser(app, "own");
  const ws = (await app.http.post("/v1/workspaces").set(bearer(owner)).send({ name: "Eval Space" })).body as { id: string };
  const users: Record<string, TestUser> = { owner };
  for (const role of ["admin", "member", "viewer"] as const) {
    const u = await registerUser(app, role.slice(0, 3));
    await app.http.post(`/v1/workspaces/${ws.id}/members`).set(bearer(owner)).send({ email: u.email, role });
    users[role] = u;
  }
  const base = `/v1/workspaces/${ws.id}/eval`;

  const world = {
    app, storage, ws: ws.id, users: users as Record<"owner" | "admin" | "member" | "viewer", TestUser>, base,
    async doc(text: string, filename = "handbook.txt"): Promise<SeededDoc> {
      const id = randomUUID();
      const key = `parsed/${ws.id}/${id}.txt`;
      storage.objects.set(key, { data: Buffer.from(text, "utf8"), contentType: "text/plain", modified: new Date() });
      const sha = createHash("sha256").update(id + text).digest();
      await withTenant(ws.id, (tx) => tx.execute(sql`INSERT INTO documents (id, workspace_id, uploaded_by, filename, mime_type, size_bytes,
        content_sha256, storage_key, parsed_text_key, parse_version, status)
        VALUES (${id}, ${ws.id}, ${owner.id}, ${filename}, 'text/plain', ${text.length}, ${sha}, ${"raw/" + id}, ${key}, 'p1', 'ready')`));
      return { id, text, key };
    },
    async dataset(name = `cand-${randomUUID().slice(0, 8)}`, kind = "synthetic"): Promise<string> {
      const id = randomUUID();
      await withTenant(ws.id, (tx) => tx.execute(sql`INSERT INTO eval_datasets (id, workspace_id, name, kind, created_by)
        VALUES (${id}, ${ws.id}, ${name}, ${kind}, ${owner.id})`));
      return id;
    },
    /** A candidate exactly as the generator writes it: pending, with span offsets in code points. */
    async candidate(datasetId: string, o: { type?: "single_hop" | "multi_hop" | "unanswerable"; question: string; answer?: string | null;
      quotes?: Array<{ doc: SeededDoc; quote: string }>; generation?: Record<string, unknown> }): Promise<SeedCase> {
      const type = o.type ?? "single_hop";
      const id = randomUUID();
      const answer = o.answer === undefined ? (type === "unanswerable" ? null : "An answer.") : o.answer;
      await withTenant(ws.id, async (tx) => {
        await tx.execute(sql`INSERT INTO eval_cases (id, workspace_id, dataset_id, case_type, question, reference_answer, generation)
          VALUES (${id}, ${ws.id}, ${datasetId}, ${type}, ${o.question}, ${answer},
            ${JSON.stringify(o.generation ?? { questionKey: o.question.toLowerCase(), promptVersion: "v1", critic: { reason: "looks fine", answerable: true },
              generator: { provider: "scripted", model: "s1" }, generatedAt: "2027-01-01T00:00:00+00:00" })}::jsonb)`);
        for (const q of o.quotes ?? []) {
          const at = q.doc.text.indexOf(q.quote);
          if (at < 0) throw new Error("quote not in doc");
          const start = Array.from(q.doc.text.slice(0, at)).length;
          const end = start + Array.from(q.quote).length;
          await tx.execute(sql`INSERT INTO eval_case_evidence (workspace_id, case_id, document_id, parse_version, char_start, char_end, evidence_text)
            VALUES (${ws.id}, ${id}, ${q.doc.id}, 'p1', ${start}, ${end}, ${q.quote})`);
        }
      });
      return { id, datasetId };
    },
    url: (datasetId: string, suffix = "") => `${base}/datasets/${datasetId}${suffix}`,
    get: (u: TestUser, path: string) => app.http.get(path).set(bearer(u)),
    send: (method: "post" | "patch", u: TestUser, path: string, body: unknown) => app.http[method](path).set(bearer(u)).send(body as object),
    async caseOf(datasetId: string, caseId: string, u: TestUser = owner) {
      return (await app.http.get(`${base}/datasets/${datasetId}/cases/${caseId}`).set(bearer(u))).body;
    },
    async approve(datasetId: string, caseId: string, u: TestUser = users["member"]!, type = "single_hop") {
      const c = await world.caseOf(datasetId, caseId);
      return app.http.post(`${base}/datasets/${datasetId}/cases/${caseId}/approve`).set(bearer(u))
        .send({ revision: c.revision, checklist: type === "unanswerable" ? UNANSWERABLE_CHECKLIST : FULL_CHECKLIST });
    },
    async detail(datasetId: string, u: TestUser = owner) {
      return (await app.http.get(`${base}/datasets/${datasetId}`).set(bearer(u))).body;
    },
    async freeze(datasetId: string, lineage = "core-golden", u: TestUser = users["admin"]!) {
      const d = await world.detail(datasetId);
      return app.http.post(`${base}/datasets/${datasetId}/golden`).set(bearer(u))
        .send({ lineage, approvalSnapshot: d.approvalSnapshot, expectedApproved: d.stats.approved, confirm: true });
    },
  };
  return world;
}
export type EvalWorld = Awaited<ReturnType<typeof evalWorld>>;

export const TEXT_A = "Refunds are available within 14 days of purchase. Shipping takes five business days for domestic orders. 🚚 Gift cards never expire.";
export const TEXT_B = "Warranty claims require the original receipt. Support is open on weekdays from nine to five.";
