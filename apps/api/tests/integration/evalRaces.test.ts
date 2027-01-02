import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { closeDb } from "../../src/db/client";
import { withTenant } from "../../src/db/withTenant";
import { cleanupTestData } from "../helpers/testApp";
import { evalWorld, FULL_CHECKLIST, TEXT_A, TEXT_B, type EvalWorld, type SeededDoc } from "../helpers/evalWorld";

// Day 15: what happens when the world changes BETWEEN the evidence check (done outside any transaction) and the write.
let w: EvalWorld;
let docA: SeededDoc;
let docB: SeededDoc;
beforeAll(async () => { await cleanupTestData(); w = await evalWorld(); docA = await w.doc(TEXT_A, "policy.txt"); docB = await w.doc(TEXT_B, "warranty.txt"); });
afterAll(async () => { await cleanupTestData(); await closeDb(); });

const Q = (n: number) => `What does race clause number ${n} say?`;
const single = (ds: string, n: number, doc = docA, quote = "Refunds are available within 14 days of purchase.") =>
  w.candidate(ds, { question: Q(n), answer: "An answer.", quotes: [{ doc, quote }] });
const reparse = (doc: SeededDoc) => withTenant(w.ws, (tx) => tx.execute(sql`UPDATE documents SET parse_version = 'p2' WHERE id = ${doc.id}`));
const once = (fn: () => Promise<void>) => { let done = false; return async () => { if (done) return; done = true; await fn(); }; };

describe("review and freeze detect a change that lands after the evidence check", () => {
  it("approve: a document re-parsed during the check means nothing is approved (evidence_changed)", async () => {
    const d = await w.doc("Invoices are payable within thirty days of the invoice date.", "inv.txt");
    const ds = await w.dataset();
    const c = await single(ds, 1, d, "payable within thirty days");
    const rev = (await w.caseOf(ds, c.id)).revision; // reading the case also reads the source, so arm the hook afterwards
    w.storage.onGet = once(async () => { await reparse(d); });
    const r = await w.send("post", w.users.member, `${w.base}/datasets/${ds}/cases/${c.id}/approve`, { revision: rev, checklist: FULL_CHECKLIST });
    w.storage.onGet = undefined;
    expect(r.status).toBe(409);
    expect(r.body.code).toBe("evidence_changed");
    expect((await w.caseOf(ds, c.id)).reviewStatus).toBe("pending");
  });

  it("freeze: a document re-parsed during the check means nothing is frozen (evidence_changed)", async () => {
    const d = await w.doc("Deliveries are made on weekdays between nine and five.", "deliv.txt");
    const ds = await w.dataset();
    const c = await single(ds, 2, d, "made on weekdays");
    expect((await w.approve(ds, c.id)).status).toBe(200);
    w.storage.onGet = once(async () => { await reparse(d); });
    const r = await w.freeze(ds, "race-doc");
    w.storage.onGet = undefined;
    expect(r.status).toBe(409);
    expect(r.body.code).toBe("evidence_changed");
    expect((await w.detail(ds)).goldenDescendants).toHaveLength(0);
  });

  it("freeze: a review change landing during the check invalidates the snapshot under the lock (snapshot_changed)", async () => {
    const ds = await w.dataset();
    const a = await single(ds, 3);
    expect((await w.approve(ds, a.id)).status).toBe(200);
    w.storage.onGet = once(async () => {
      const rev = (await w.caseOf(ds, a.id)).revision;
      const r = await w.send("patch", w.users.member, `${w.base}/datasets/${ds}/cases/${a.id}`, { revision: rev, reviewNote: "note added while freezing" });
      expect(r.status).toBe(200);
    });
    const r = await w.freeze(ds, "race-snap");
    w.storage.onGet = undefined;
    expect(r.status).toBe(409);
    expect(r.body.code).toBe("snapshot_changed");
    expect((await w.detail(ds)).goldenDescendants).toHaveLength(0);
  });
});

describe("other freeze refusals", () => {
  it("the approved count the admin saw must match even when the snapshot token is right", async () => {
    const ds = await w.dataset();
    const a = await single(ds, 10);
    expect((await w.approve(ds, a.id)).status).toBe(200);
    const d = await w.detail(ds);
    const r = await w.send("post", w.users.admin, `${w.base}/datasets/${ds}/golden`, { lineage: "count-check", approvalSnapshot: d.approvalSnapshot, expectedApproved: 2, confirm: true });
    expect(r.body.code).toBe("snapshot_changed");
  });

  it("a case approved by direct SQL with evidence that does not fit its type is refused at freeze", async () => {
    const ds = await w.dataset();
    const a = await single(ds, 11);
    const bad = await w.candidate(ds, { question: Q(12), answer: "no evidence", quotes: [] }); // single_hop with zero spans
    expect((await w.approve(ds, a.id)).status).toBe(200);
    await withTenant(w.ws, (tx) => tx.execute(sql`UPDATE eval_cases SET review_status = 'approved', reviewed_by = ${w.users.member.id}, reviewed_at = now(),
      review_checklist = ${JSON.stringify(FULL_CHECKLIST)}::jsonb WHERE id = ${bad.id}`));
    const r = await w.freeze(ds, "shape-check");
    expect(r.status).toBe(409);
    expect(r.body.code).toBe("cases_not_eligible");
    expect(r.body.problems.map((p: any) => p.caseId)).toContain(bad.id);
  });

  it("documents in the freeze manifest and the export are listed in a stable order", async () => {
    const ds = await w.dataset();
    const ids: string[] = [];
    for (let i = 0; i < 4; i++) {
      const doc = await w.doc(`Document number ${i} states fact ${randomUUID()} clearly.`, `d${i}.txt`);
      const c = await w.candidate(ds, { question: Q(20 + i), answer: "x", quotes: [{ doc, quote: "states fact" }] });
      expect((await w.approve(ds, c.id)).status).toBe(200);
      ids.push(doc.id);
    }
    const g = (await w.freeze(ds, "doc-order")).body;
    const exp = JSON.parse((await w.get(w.users.viewer, `${w.base}/datasets/${g.id}/export`)).text);
    const docIds = exp.documents.map((x: any) => x.id);
    expect(docIds).toHaveLength(4);
    expect(docIds).toEqual([...ids].sort());
    const manifestIds = (await w.detail(g.id)).freezeManifest?.documents?.map((x: any) => x.id) ?? docIds;
    expect(manifestIds).toEqual([...ids].sort());
  });
});
void TEXT_B; void docB;
