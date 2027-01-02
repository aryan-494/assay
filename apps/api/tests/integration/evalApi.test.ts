import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { closeDb } from "../../src/db/client";
import { bearer, cleanupTestData, registerUser } from "../helpers/testApp";
import { evalWorld, FULL_CHECKLIST, TEXT_A, TEXT_B, UNANSWERABLE_CHECKLIST, type EvalWorld, type SeededDoc } from "../helpers/evalWorld";
import { canonicalJson, questionKey } from "../../src/modules/eval/eval.canonical";

let w: EvalWorld;
let docA: SeededDoc;
let docB: SeededDoc;
beforeAll(async () => {
  await cleanupTestData();
  w = await evalWorld();
  docA = await w.doc(TEXT_A, "policy.txt");
  docB = await w.doc(TEXT_B, "warranty.txt");
});
afterAll(async () => { await cleanupTestData(); await closeDb(); });

const Q = (n: number) => `What does policy clause number ${n} say?`;
async function single(ds: string, n: number) {
  return w.candidate(ds, { question: Q(n), answer: "Refunds within 14 days.", quotes: [{ doc: docA, quote: "Refunds are available within 14 days of purchase." }] });
}
const path = (ds: string, c: string, s = "") => `${w.base}/datasets/${ds}/cases/${c}${s}`;

describe("reading: RBAC, tenant scope, pagination", () => {
  it("viewers can read; strangers and other workspaces get 404; unauthenticated gets 401", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 1);
    expect((await w.get(w.users.viewer, `${w.base}/datasets`)).status).toBe(200);
    expect((await w.get(w.users.viewer, path(ds, c.id))).status).toBe(200);
    const stranger = await registerUser(w.app, "str");
    expect((await w.get(stranger, `${w.base}/datasets`)).status).toBe(404);
    expect((await w.app.http.get(`${w.base}/datasets`)).status).toBe(401);
    // a second workspace of the same user cannot see the first workspace's dataset by id
    const other = (await w.app.http.post("/v1/workspaces").set(bearer(stranger)).send({ name: "Other Space" })).body;
    expect((await w.get(stranger, `/v1/workspaces/${other.id}/eval/datasets/${ds}`)).status).toBe(404);
    expect((await w.get(stranger, `/v1/workspaces/${other.id}/eval/datasets/${ds}/cases/${c.id}`)).status).toBe(404);
  });

  it("lists datasets with counts and pages cases with filters and a keyset cursor", async () => {
    const ds = await w.dataset("paging");
    for (let i = 0; i < 5; i++) await single(ds, 100 + i);
    await w.candidate(ds, { type: "unanswerable", question: "What is the CEO's favourite colour?", answer: null });
    const list = (await w.get(w.users.viewer, `${w.base}/datasets?limit=100`)).body;
    const row = list.items.find((d: any) => d.id === ds);
    expect(row.counts).toEqual({ total: 6, pending: 6, approved: 0, rejected: 0 });
    const seen: string[] = [];
    let cursor: string | null = null;
    do {
      const page: any = (await w.get(w.users.viewer, `${w.base}/datasets/${ds}/cases?limit=2${cursor ? `&cursor=${cursor}` : ""}`)).body;
      expect(page.items.length).toBeLessThanOrEqual(2);
      seen.push(...page.items.map((i: any) => i.id));
      cursor = page.nextCursor;
    } while (cursor);
    expect(new Set(seen).size).toBe(6);
    const un = (await w.get(w.users.viewer, `${w.base}/datasets/${ds}/cases?type=unanswerable`)).body;
    expect(un.items).toHaveLength(1);
    expect((await w.get(w.users.viewer, `${w.base}/datasets/${ds}/cases?status=approved`)).body.items).toHaveLength(0);
  });

  it("rejects out-of-range limits, unknown filters, bad ids and forged cursors with 422", async () => {
    const ds = await w.dataset();
    for (const q of ["limit=0", "limit=101", "status=done", "type=x", "cursor=%%%", "cursor=" + Buffer.from('["x","y"]').toString("base64url"), "bogus=1"]) {
      expect((await w.get(w.users.viewer, `${w.base}/datasets/${ds}/cases?${q}`)).status, q).toBe(422);
    }
    expect((await w.get(w.users.viewer, `${w.base}/datasets/not-a-uuid`)).status).toBe(422);
  });

  it("dataset detail reports distribution, snapshot and generation progress", async () => {
    const ds = await w.dataset();
    await single(ds, 200);
    await w.candidate(ds, { type: "unanswerable", question: "Who won the 1998 World Cup according to these documents?", answer: null });
    const d = await w.detail(ds);
    expect(d.stats).toMatchObject({ total: 2, pending: 2, approved: 0, rejected: 0 });
    expect(d.stats.byType.unanswerable.total).toBe(1);
    expect(d.approvalSnapshot).toMatch(/^[0-9a-f]{64}$/);
    expect(d.generation).toBeNull();
  });
});

describe("evidence inspection", () => {
  it("shows exact spans with surrounding context, including astral characters before the span", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: Q(300), answer: "Gift cards never expire.", quotes: [{ doc: docA, quote: "Gift cards never expire." }] });
    const body = await w.caseOf(ds, c.id);
    const e = body.evidence[0];
    expect(e).toMatchObject({ status: "valid", text: "Gift cards never expire.", filename: "policy.txt", documentId: docA.id });
    expect(e.before.endsWith("🚚 ")).toBe(true); // offsets are code points, not UTF-16 units
    expect(e.charEnd - e.charStart).toBe(Array.from("Gift cards never expire.").length);
  });

  it("flags changed text, deleted documents, new parse versions and unreadable sources, each on its own", async () => {
    const d = await w.doc("Alpha beta gamma delta epsilon zeta eta theta.", "mutable.txt");
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: Q(301), answer: "x", quotes: [{ doc: d, quote: "gamma delta epsilon" }] });
    const status = async () => (await w.caseOf(ds, c.id)).evidence[0].status;
    expect(await status()).toBe("valid");
    const original = w.storage.objects.get(d.key)!.data;
    w.storage.objects.set(d.key, { ...w.storage.objects.get(d.key)!, data: Buffer.from("Alpha beta gamma DELTA epsilon zeta eta theta.") });
    expect(await status()).toBe("text_mismatch");
    w.storage.objects.set(d.key, { ...w.storage.objects.get(d.key)!, data: Buffer.from("short") });
    expect(await status()).toBe("out_of_range");
    w.storage.objects.set(d.key, { ...w.storage.objects.get(d.key)!, data: original });
    w.storage.failGet.add(d.key);
    expect(await status()).toBe("source_unavailable");
    w.storage.failGet.clear();
    const { withTenant } = await import("../../src/db/withTenant");
    const { sql } = await import("drizzle-orm");
    await withTenant(w.ws, (tx) => tx.execute(sql`UPDATE documents SET parse_version = 'p2' WHERE id = ${d.id}`));
    expect(await status()).toBe("parse_version_changed");
    await withTenant(w.ws, (tx) => tx.execute(sql`UPDATE documents SET parse_version = 'p1', deleted_at = now() WHERE id = ${d.id}`));
    expect(await status()).toBe("document_deleted");
  });
});

describe("review workflow", () => {
  it("approve needs every checklist item, a member role and valid evidence; records the reviewer", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 400);
    const cur = await w.caseOf(ds, c.id);
    expect((await w.send("post", w.users.viewer, path(ds, c.id, "/approve"), { revision: cur.revision, checklist: FULL_CHECKLIST })).status).toBe(403);
    for (const bad of [{}, { ...FULL_CHECKLIST, answerCorrect: false }, { questionClear: true }, { ...FULL_CHECKLIST, extra: true }]) {
      const r = await w.send("post", w.users.member, path(ds, c.id, "/approve"), { revision: cur.revision, checklist: bad });
      expect(r.status).toBe(422);
    }
    expect((await w.caseOf(ds, c.id)).reviewStatus).toBe("pending");
    const ok = await w.send("post", w.users.member, path(ds, c.id, "/approve"), { revision: cur.revision, checklist: FULL_CHECKLIST });
    expect(ok.status).toBe(200);
    expect(ok.body).toMatchObject({ reviewStatus: "approved", reviewedBy: w.users.member.id });
    expect(ok.body.reviewedAt).toBeTruthy();
    expect(ok.body.revision).toBeGreaterThan(cur.revision);
  });

  it("an unanswerable case needs its own checklist and must have no evidence", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { type: "unanswerable", question: "What is the airspeed of an unladen swallow?", answer: null });
    const cur = await w.caseOf(ds, c.id);
    expect((await w.send("post", w.users.member, path(ds, c.id, "/approve"), { revision: cur.revision, checklist: FULL_CHECKLIST })).status).toBe(422);
    expect((await w.send("post", w.users.member, path(ds, c.id, "/approve"), { revision: cur.revision, checklist: UNANSWERABLE_CHECKLIST })).status).toBe(200);
  });

  it("refuses approval when the evidence no longer matches the source", async () => {
    const d = await w.doc("The quick brown fox jumps over the lazy dog near the river bank.", "fox.txt");
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: Q(410), answer: "fox", quotes: [{ doc: d, quote: "jumps over the lazy dog" }] });
    w.storage.objects.set(d.key, { ...w.storage.objects.get(d.key)!, data: Buffer.from("The quick brown fox leaps over the lazy dog near the river bank.") });
    const r = await w.approve(ds, c.id);
    expect(r.status).toBe(409);
    expect(r.body.code).toBe("evidence_invalid");
    expect(r.body.problems[0].status).toBe("text_mismatch");
    expect((await w.caseOf(ds, c.id)).reviewStatus).toBe("pending");
  });

  it("refuses approval when the evidence shape contradicts the case type", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { type: "multi_hop", question: Q(420), answer: "a", quotes: [{ doc: docA, quote: "Gift cards never expire." }] });
    const r = await w.approve(ds, c.id);
    expect(r.status).toBe(409);
    expect(r.body.code).toBe("evidence_shape_invalid");
  });

  it("stale revisions and repeated transitions are conflicts, never silent overwrites", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 430);
    const rev = (await w.caseOf(ds, c.id)).revision;
    expect((await w.send("post", w.users.member, path(ds, c.id, "/approve"), { revision: rev, checklist: FULL_CHECKLIST })).status).toBe(200);
    const again = await w.send("post", w.users.admin, path(ds, c.id, "/approve"), { revision: rev, checklist: FULL_CHECKLIST });
    expect(again.status).toBe(409);
    expect(again.body.code).toBe("stale_revision");
    expect(again.body.currentRevision).toBeGreaterThan(rev);
    const fresh = await w.send("post", w.users.admin, path(ds, c.id, "/approve"), { revision: again.body.currentRevision, checklist: FULL_CHECKLIST });
    expect(fresh.status).toBe(409);
    expect(fresh.body.code).toBe("invalid_transition");
    const rej = await w.send("post", w.users.admin, path(ds, c.id, "/reject"), { revision: again.body.currentRevision });
    expect(rej.body.code).toBe("invalid_transition");
  });

  it("two reviewers racing on one revision: exactly one wins", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 440);
    const rev = (await w.caseOf(ds, c.id)).revision;
    const results = await Promise.all([
      w.send("post", w.users.member, path(ds, c.id, "/approve"), { revision: rev, checklist: FULL_CHECKLIST }),
      w.send("post", w.users.admin, path(ds, c.id, "/reject"), { revision: rev, reason: "not clear" }),
    ]);
    expect(results.map((r) => r.status).sort()).toEqual([200, 409]);
  });

  it("reject records reviewer and note; reopen returns to pending and clears the review", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 450);
    const rev = (await w.caseOf(ds, c.id)).revision;
    const rej = await w.send("post", w.users.member, path(ds, c.id, "/reject"), { revision: rev, reason: "ambiguous wording" });
    expect(rej.body).toMatchObject({ reviewStatus: "rejected", reviewedBy: w.users.member.id, reviewNote: "ambiguous wording" });
    const re = await w.send("post", w.users.member, path(ds, c.id, "/reopen"), { revision: rej.body.revision });
    expect(re.body).toMatchObject({ reviewStatus: "pending", reviewedBy: null, reviewedAt: null, reviewChecklist: null });
    expect((await w.send("post", w.users.member, path(ds, c.id, "/reopen"), { revision: re.body.revision })).body.code).toBe("invalid_transition");
  });

  it("a material edit to an approved case demotes it to pending; a note-only edit does not", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 460);
    const appr = (await w.approve(ds, c.id)).body;
    const note = await w.send("patch", w.users.member, path(ds, c.id), { revision: appr.revision, reviewNote: "checked twice" });
    expect(note.body).toMatchObject({ reviewStatus: "approved", reviewNote: "checked twice" });
    const edit = await w.send("patch", w.users.member, path(ds, c.id), { revision: note.body.revision, referenceAnswer: "Refunds within fourteen days." });
    expect(edit.status).toBe(200);
    expect(edit.body).toMatchObject({ reviewStatus: "pending", reviewedBy: null, reviewedAt: null, reviewChecklist: null, referenceAnswer: "Refunds within fourteen days." });
    const noop = await w.send("patch", w.users.member, path(ds, c.id), { revision: edit.body.revision, referenceAnswer: "Refunds within fourteen days." });
    expect(noop.body.revision).toBe(edit.body.revision);
  });

  it("edit validation: role, stale revision, empty body, unknown fields, type rules, duplicates", async () => {
    const ds = await w.dataset();
    const c = await single(ds, 470);
    const other = await single(ds, 471);
    const rev = (await w.caseOf(ds, c.id)).revision;
    expect((await w.send("patch", w.users.viewer, path(ds, c.id), { revision: rev, question: "Is this allowed for viewers?" })).status).toBe(403);
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev })).status).toBe(422);
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, question: "Short?" })).status).toBe(422);
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, question: "Valid question here?", datasetId: ds })).status).toBe(422);
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, question: "Has control\u0007 character?" })).status).toBe(422);
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, referenceAnswer: null })).status).toBe(422);
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, caseType: "multi_hop" })).status).toBe(422); // one span only
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev + 5, question: "Valid question here?" })).body.code).toBe("stale_revision");
    const dup = await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, question: ` ${Q(471).toUpperCase()} ` });
    expect(dup.body.code).toBe("duplicate_question");
    expect(other.id).not.toBe(c.id);
    const un = await w.candidate(ds, { type: "unanswerable", question: "What colour is the moon's hidden side?", answer: null });
    const unRev = (await w.caseOf(ds, un.id)).revision;
    expect((await w.send("patch", w.users.member, path(ds, un.id), { revision: unRev, referenceAnswer: "Grey." })).status).toBe(422);
    expect((await w.send("patch", w.users.member, path(ds, un.id), { revision: unRev, caseType: "single_hop" })).status).toBe(422);
  });

  it("a multi-hop case can be re-typed to single-hop only when its evidence fits", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { type: "multi_hop", question: Q(480), answer: "both", quotes: [
      { doc: docA, quote: "Shipping takes five business days for domestic orders." }, { doc: docB, quote: "Support is open on weekdays" }] });
    const rev = (await w.caseOf(ds, c.id)).revision;
    expect((await w.send("patch", w.users.member, path(ds, c.id), { revision: rev, caseType: "single_hop" })).status).toBe(422);
    const ok = await w.approve(ds, c.id, w.users.member, "multi_hop");
    expect(ok.status).toBe(200);
  });

  it("writes an audit entry per review action with no question text in it", async () => {
    const { withTenant } = await import("../../src/db/withTenant");
    const { sql } = await import("drizzle-orm");
    const ds = await w.dataset();
    const c = await single(ds, 490);
    await w.approve(ds, c.id);
    const rows = (await withTenant(w.ws, (tx) => tx.execute(sql`SELECT action, metadata FROM audit_log WHERE entity_id = ${c.id}`))).rows as any[];
    expect(rows.map((r) => r.action)).toContain("eval.case.approve");
    expect(JSON.stringify(rows)).not.toContain("policy clause");
  });
});

describe("golden promotion, freezing and export", () => {
  async function approvedSet(n: number, prefix = 500) {
    const ds = await w.dataset();
    const ids: string[] = [];
    for (let i = 0; i < n; i++) ids.push((await single(ds, prefix + i)).id);
    for (const id of ids) expect((await w.approve(ds, id)).status).toBe(200);
    return { ds, ids };
  }

  it("requires the admin role, a typed confirmation and at least one approved case", async () => {
    const { ds } = await approvedSet(1, 600);
    const d = await w.detail(ds);
    const body = { lineage: "core-golden", approvalSnapshot: d.approvalSnapshot, expectedApproved: 1, confirm: true };
    expect((await w.send("post", w.users.member, `${w.base}/datasets/${ds}/golden`, body)).status).toBe(403);
    expect((await w.send("post", w.users.admin, `${w.base}/datasets/${ds}/golden`, { ...body, confirm: false })).status).toBe(422);
    expect((await w.send("post", w.users.admin, `${w.base}/datasets/${ds}/golden`, { ...body, lineage: "Bad Name" })).status).toBe(422);
    const empty = await w.dataset();
    await single(empty, 601);
    const none = await w.send("post", w.users.admin, `${w.base}/datasets/${empty}/golden`, { ...body, approvalSnapshot: "0".repeat(64) });
    expect(none.body.code).toBe("no_approved_cases");
  });

  it("freezes a copy: source stays open and unchanged, golden keeps reviewers and spans, versions increase", async () => {
    const { ds, ids } = await approvedSet(3, 610);
    const r = await w.freeze(ds, "release-set");
    expect(r.status).toBe(201);
    expect(r.body).toMatchObject({ name: "release-set-v1", version: 1, caseCount: 3, sourceDatasetId: ds });
    const src = await w.detail(ds);
    expect(src.frozenAt).toBeNull();
    expect(src.kind).toBe("synthetic");
    expect(src.goldenDescendants.map((g: any) => g.id)).toEqual([r.body.id]);
    const gold = await w.detail(r.body.id);
    expect(gold).toMatchObject({ kind: "golden", version: 1, lineage: "release-set", sourceDatasetId: ds });
    expect(gold.frozenAt).toBeTruthy();
    const cases = (await w.get(w.users.viewer, `${w.base}/datasets/${r.body.id}/cases`)).body.items;
    expect(cases).toHaveLength(3);
    expect(cases.every((c: any) => c.reviewStatus === "approved" && c.reviewedBy === w.users.member.id)).toBe(true);
    const one = await w.caseOf(r.body.id, cases[0].id);
    expect(one.datasetFrozen).toBe(true);
    expect(ids).toContain(one.sourceCaseId);
    expect(one.evidence[0]).toMatchObject({ status: "valid", documentId: docA.id });
    // reviewing the source afterwards is still possible and does not touch the golden copy
    const reopened = await w.send("post", w.users.member, path(ds, ids[0]!, "/reopen"), { revision: (await w.caseOf(ds, ids[0]!)).revision });
    expect(reopened.status).toBe(200);
    expect((await w.detail(r.body.id)).stats.approved).toBe(3);
    // a different approved set freezes as version 2 of the same lineage
    const again = await w.freeze(ds, "release-set");
    expect(again.status).toBe(201);
    expect(again.body.version).toBe(2);
  });

  it("refuses a stale snapshot, a repeated identical freeze, and a frozen or golden target", async () => {
    const { ds, ids } = await approvedSet(2, 630);
    const d = await w.detail(ds);
    const mk = (over: object = {}) => w.send("post", w.users.admin, `${w.base}/datasets/${ds}/golden`,
      { lineage: "snap-test", approvalSnapshot: d.approvalSnapshot, expectedApproved: 2, confirm: true, ...over });
    expect((await mk({ approvalSnapshot: "f".repeat(64) })).body.code).toBe("snapshot_changed");
    expect((await mk({ expectedApproved: 3 })).body.code).toBe("snapshot_changed");
    const first = await mk();
    expect(first.status).toBe(201);
    expect((await mk()).body.code).toBe("snapshot_already_frozen");
    const promoteGolden = await w.send("post", w.users.admin, `${w.base}/datasets/${first.body.id}/golden`,
      { lineage: "snap-again", approvalSnapshot: d.approvalSnapshot, expectedApproved: 2, confirm: true });
    expect(promoteGolden.status).toBe(409);
    // an edit after the page was loaded changes the snapshot
    const rev = (await w.caseOf(ds, ids[0]!)).revision;
    expect((await w.send("patch", w.users.member, path(ds, ids[0]!), { revision: rev, reviewNote: "late note" })).status).toBe(200);
    expect((await mk({ lineage: "snap-late" })).body.code).toBe("snapshot_changed");
  });

  it("concurrent identical freezes: exactly one succeeds and exactly one golden dataset exists", async () => {
    const { ds } = await approvedSet(2, 650);
    const results = await Promise.all([w.freeze(ds, "race-set"), w.freeze(ds, "race-set"), w.freeze(ds, "race-set")]);
    const codes = results.map((r) => r.status).sort();
    expect(codes).toEqual([201, 409, 409]);
    expect((await w.detail(ds)).goldenDescendants).toHaveLength(1);
  });

  it("a review decision racing a freeze is either included in it or leaves it untouched, never half applied", async () => {
    const { ds, ids } = await approvedSet(3, 670);
    const d = await w.detail(ds);
    const rev = (await w.caseOf(ds, ids[0]!)).revision;
    const [freeze, reject] = await Promise.all([
      w.send("post", w.users.admin, `${w.base}/datasets/${ds}/golden`, { lineage: "race-review", approvalSnapshot: d.approvalSnapshot, expectedApproved: 3, confirm: true }),
      w.send("post", w.users.member, path(ds, ids[0]!, "/reopen"), { revision: rev }),
    ]);
    expect([201, 409]).toContain(freeze.status);
    expect([200, 409]).toContain(reject.status);
    const after = await w.detail(ds);
    if (freeze.status === 201) expect((await w.detail(freeze.body.id)).stats.approved).toBe(3);
    else expect(after.goldenDescendants).toHaveLength(0);
  });

  it("refuses to freeze when a span no longer matches, when a document is deleted, and on duplicate questions", async () => {
    const d = await w.doc("Invoices are payable within thirty days of the invoice date.", "invoices.txt");
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: Q(690), answer: "thirty days", quotes: [{ doc: d, quote: "payable within thirty days" }] });
    expect((await w.approve(ds, c.id)).status).toBe(200);
    w.storage.objects.set(d.key, { ...w.storage.objects.get(d.key)!, data: Buffer.from("Invoices are payable within forty days of the invoice date.") });
    const r = await w.freeze(ds, "stale-evidence");
    expect(r.status).toBe(409);
    expect(r.body).toMatchObject({ code: "evidence_invalid", problems: [{ caseId: c.id, problem: "evidence_text_mismatch" }] });
    expect((await w.detail(ds)).goldenDescendants).toHaveLength(0);
    // duplicates that slipped in through direct SQL are caught at freeze time as well
    const ds2 = await w.dataset();
    const a = await single(ds2, 691);
    const b = await w.candidate(ds2, { question: Q(691).toUpperCase(), answer: "dup", quotes: [{ doc: docA, quote: "Gift cards never expire." }], generation: { questionKey: "different-key" } });
    await w.approve(ds2, a.id); await w.approve(ds2, b.id);
    const dup = await w.freeze(ds2, "dup-set");
    expect(dup.body).toMatchObject({ code: "cases_not_eligible" });
    expect(dup.body.problems[0].problem).toBe("duplicate_question");
  });

  it("export is deterministic, self-verifying and only for frozen golden datasets", async () => {
    const { ds } = await approvedSet(2, 700);
    const un = await w.candidate(ds, { type: "unanswerable", question: "Which planet hosts the company headquarters?", answer: null });
    expect((await w.approve(ds, un.id, w.users.member, "unanswerable")).status).toBe(200);
    expect((await w.get(w.users.viewer, `${w.base}/datasets/${ds}/export`)).body.code).toBe("dataset_not_golden");
    const g = (await w.freeze(ds, "export-set")).body;
    const a = await w.get(w.users.viewer, `${w.base}/datasets/${g.id}/export`);
    const b = await w.get(w.users.owner, `${w.base}/datasets/${g.id}/export`);
    expect(a.status).toBe(200);
    expect(a.text).toBe(b.text);
    expect(a.headers["content-disposition"]).toContain("export-set-v1.json");
    const doc = JSON.parse(a.text);
    expect(doc).toMatchObject({ format: "assay.golden", formatVersion: 1, dataset: { id: g.id, version: 1, caseCount: 3, sourceDatasetId: ds } });
    const { contentSha256, ...rest } = doc;
    expect(contentSha256).toBe(createHash("sha256").update(canonicalJson(rest)).digest("hex"));
    expect(a.headers["x-content-sha256"]).toBe(contentSha256);
    expect(doc.documents.map((x: any) => x.id)).toEqual([docA.id]);
    expect(doc.cases.map((c: any) => c.id)).toEqual([...doc.cases.map((c: any) => c.id)].sort());
    const un2 = doc.cases.find((c: any) => c.type === "unanswerable");
    expect(un2).toMatchObject({ referenceAnswer: null, evidence: [] });
    const ans = doc.cases.find((c: any) => c.type === "single_hop");
    expect(ans.evidence[0]).toMatchObject({ documentId: docA.id, parseVersion: "p1", text: "Refunds are available within 14 days of purchase." });
    expect(ans.review.reviewedBy).toBe(w.users.member.id);
    expect(ans.provenance.generator).toEqual({ provider: "scripted", model: "s1" });
    expect(JSON.stringify(doc)).not.toMatch(/@test\.assay/); // reviewers are ids, never emails
    expect(questionKey(ans.question)).toBeTruthy();
  });
});
