import { randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { eq, sql } from "drizzle-orm";
import { closeDb, db } from "../../src/db/client";
import { pgCodeOf } from "../../src/db/errors";
import { workspaces } from "../../src/db/schema";
import { withTenant } from "../../src/db/withTenant";
import { cleanupTestData } from "../helpers/testApp";
import { evalWorld, TEXT_A, type EvalWorld, type SeededDoc } from "../helpers/evalWorld";

let w: EvalWorld;
let doc: SeededDoc;
beforeAll(async () => { await cleanupTestData(); w = await evalWorld(); doc = await w.doc(TEXT_A); });
afterAll(async () => { await cleanupTestData(); await closeDb(); });

const run = (q: ReturnType<typeof sql>, ws?: string) => withTenant(ws ?? w.ws, (tx) => tx.execute(q));
/** The SQLSTATE a statement fails with (each statement in its own transaction). */
async function code(q: ReturnType<typeof sql>, ws?: string): Promise<string | undefined> {
  try { await run(q, ws); } catch (e) { return pgCodeOf(e); }
  return "NO_ERROR";
}
const rows = async (q: ReturnType<typeof sql>, ws?: string) => ((await run(q, ws)) as any).rows as any[];

/** A frozen golden dataset produced by the real API, plus one of its cases and evidence rows. */
async function golden() {
  const ds = await w.dataset();
  const c = await w.candidate(ds, { question: `What does invariants clause ${randomUUID().slice(0, 6)} say?`, answer: "Gift cards do not expire.", quotes: [{ doc, quote: "Gift cards never expire." }] });
  expect((await w.approve(ds, c.id)).status).toBe(200);
  const f = (await w.freeze(ds, "inv-golden")).body;
  const gc = (await rows(sql`SELECT id FROM eval_cases WHERE dataset_id = ${f.id}`))[0].id as string;
  const ev = (await rows(sql`SELECT id::text FROM eval_case_evidence WHERE case_id = ${gc}`))[0].id as string;
  return { source: ds, sourceCase: c.id, id: f.id as string, caseId: gc, evId: ev };
}

describe("frozen datasets are immutable for every writer", () => {
  it("blocks update, delete and insert of cases, evidence and the dataset itself (SQLSTATE EF001)", async () => {
    const g = await golden();
    expect(await code(sql`UPDATE eval_cases SET question = 'Changed question text here?' WHERE id = ${g.caseId}`)).toBe("EF001");
    expect(await code(sql`UPDATE eval_cases SET review_note = 'x' WHERE id = ${g.caseId}`)).toBe("EF001");
    expect(await code(sql`DELETE FROM eval_cases WHERE id = ${g.caseId}`)).toBe("EF001");
    expect(await code(sql`DELETE FROM eval_cases WHERE dataset_id = ${g.id}`)).toBe("EF001");
    expect(await code(sql`INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, reference_answer)
      VALUES (${w.ws}, ${g.id}, 'single_hop', 'A sneaky late addition?', 'yes')`)).toBe("EF001");
    expect(await code(sql`UPDATE eval_case_evidence SET char_end = char_end + 1 WHERE id = ${g.evId}`)).toBe("EF001");
    expect(await code(sql`DELETE FROM eval_case_evidence WHERE id = ${g.evId}`)).toBe("EF001");
    expect(await code(sql`INSERT INTO eval_case_evidence (workspace_id, case_id, document_id, parse_version, char_start, char_end, evidence_text)
      VALUES (${w.ws}, ${g.caseId}, ${doc.id}, 'p1', 0, 1, 'R')`)).toBe("EF001");
    expect(await code(sql`UPDATE eval_datasets SET name = 'renamed' WHERE id = ${g.id}`)).toBe("EF001");
    expect(await code(sql`UPDATE eval_datasets SET frozen_at = NULL WHERE id = ${g.id}`)).toBe("EF001");
    expect(await code(sql`DELETE FROM eval_datasets WHERE id = ${g.id}`)).toBe("EF001");
    expect((await rows(sql`SELECT count(*)::int AS n FROM eval_cases WHERE dataset_id = ${g.id}`))[0].n).toBe(1);
  });

  it("blocks moving a case into a frozen dataset, and out of it", async () => {
    const g = await golden();
    const open = await w.dataset();
    const c = await w.candidate(open, { question: "Can this case be moved anywhere at all?", answer: "no" });
    expect(await code(sql`UPDATE eval_cases SET dataset_id = ${g.id} WHERE id = ${c.id}`)).toBe("EF001");
    expect(await code(sql`UPDATE eval_cases SET dataset_id = ${open} WHERE id = ${g.caseId}`)).toBe("EF001");
    const other = await w.dataset();
    expect(await code(sql`UPDATE eval_cases SET dataset_id = ${other} WHERE id = ${c.id}`)).toBe("EF005");
  });

  it("a source dataset that has golden descendants cannot be deleted", async () => {
    const g = await golden();
    expect(await code(sql`DELETE FROM eval_datasets WHERE id = ${g.source}`)).toBe("23503");
  });

  it("a generic freeze also protects synthetic datasets (worker-side freeze from Day 14 keeps working)", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: "Will this be frozen in place?", answer: "yes" });
    await run(sql`UPDATE eval_datasets SET frozen_at = now() WHERE id = ${ds}`);
    expect(await code(sql`UPDATE eval_cases SET question = 'Edited after freeze, is it allowed?' WHERE id = ${c.id}`)).toBe("EF001");
  });

  it("tenant cleanup still works: deleting the workspace removes frozen datasets, cases and evidence", async () => {
    const other = await evalWorld();
    const d = await other.doc(TEXT_A);
    const ds = await other.dataset();
    const c = await other.candidate(ds, { question: "Will cleanup work for frozen data?", answer: "yes", quotes: [{ doc: d, quote: "Gift cards never expire." }] });
    expect((await other.approve(ds, c.id)).status).toBe(200);
    const f = (await other.freeze(ds, "cleanup-set")).body;
    expect(f.id).toBeTruthy();
    await db.delete(workspaces).where(eq(workspaces.id, other.ws));
    for (const t of ["eval_datasets", "eval_cases", "eval_case_evidence"]) {
      const n = await withTenant(other.ws, (tx) => tx.execute(sql.raw(`SELECT count(*)::int AS n FROM ${t}`)));
      expect((n as any).rows[0].n, t).toBe(0);
    }
  });
});

describe("review integrity in the database", () => {
  it("bumps the revision on every real change, whoever writes, and not on a no-op", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: "Does the revision move on change?", answer: "yes" });
    const rev = async () => (await rows(sql`SELECT revision FROM eval_cases WHERE id = ${c.id}`))[0].revision as number;
    expect(await rev()).toBe(1);
    await run(sql`UPDATE eval_cases SET question = question WHERE id = ${c.id}`);
    expect(await rev()).toBe(1);
    await run(sql`UPDATE eval_cases SET review_note = 'n' WHERE id = ${c.id}`);
    expect(await rev()).toBe(2);
    await run(sql`UPDATE eval_cases SET review_note = 'm', revision = 99 WHERE id = ${c.id}`);
    expect(await rev()).toBe(3);
  });

  it("an approved case cannot be edited in place (EF004), nor its evidence, but its note can change", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: "Is approved content locked in place?", answer: "yes", quotes: [{ doc, quote: "Gift cards never expire." }] });
    expect((await w.approve(ds, c.id)).status).toBe(200);
    expect(await code(sql`UPDATE eval_cases SET question = 'Sneaky in place change, okay?' WHERE id = ${c.id}`)).toBe("EF004");
    expect(await code(sql`UPDATE eval_cases SET reference_answer = 'other' WHERE id = ${c.id}`)).toBe("EF004");
    expect(await code(sql`UPDATE eval_cases SET case_type = 'multi_hop' WHERE id = ${c.id}`)).toBe("EF004");
    expect(await code(sql`UPDATE eval_case_evidence SET char_start = 0 WHERE case_id = ${c.id}`)).toBe("EF004");
    expect(await code(sql`DELETE FROM eval_case_evidence WHERE case_id = ${c.id}`)).toBe("EF004");
    expect(await code(sql`INSERT INTO eval_case_evidence (workspace_id, case_id, document_id, parse_version, char_start, char_end, evidence_text)
      VALUES (${w.ws}, ${c.id}, ${doc.id}, 'p1', 0, 1, 'R')`)).toBe("EF004");
    expect(await code(sql`UPDATE eval_cases SET review_note = 'fine' WHERE id = ${c.id}`)).toBe("NO_ERROR");
    // a single statement may demote and edit together (that is what the API does)
    expect(await code(sql`UPDATE eval_cases SET question = 'Demoted and edited together, ok?', review_status = 'pending',
      reviewed_by = NULL, reviewed_at = NULL, review_checklist = NULL WHERE id = ${c.id}`)).toBe("NO_ERROR");
  });

  it("review state must be internally consistent (CHECK)", async () => {
    const ds = await w.dataset();
    const c = await w.candidate(ds, { question: "Is the review state consistent?", answer: "yes" });
    expect(await code(sql`UPDATE eval_cases SET review_status = 'approved' WHERE id = ${c.id}`)).toBe("23514");
    expect(await code(sql`UPDATE eval_cases SET review_status = 'approved', reviewed_by = ${w.users.member.id}, reviewed_at = now() WHERE id = ${c.id}`)).toBe("23514"); // no checklist
    expect(await code(sql`UPDATE eval_cases SET reviewed_by = ${w.users.member.id} WHERE id = ${c.id}`)).toBe("23514"); // pending but reviewed
    expect(await code(sql`UPDATE eval_cases SET review_status = 'rejected' WHERE id = ${c.id}`)).toBe("23514");
  });
});

describe("golden datasets can only exist complete, frozen and human-approved", () => {
  const goldenRow = (id: string, source: string, count: number) => sql`INSERT INTO eval_datasets (id, workspace_id, name, kind, created_by, lineage, version,
    source_dataset_id, frozen_by, freeze_manifest, snapshot_sha256)
    VALUES (${id}, ${w.ws}, ${"g-" + id}, 'golden', ${w.users.owner.id}, 'hand-made', 1, ${source}, ${w.users.owner.id},
      ${JSON.stringify({ caseCount: count })}::jsonb, ${"a".repeat(64)})`;

  it("a golden dataset left unfrozen cannot commit (EF007); a case-count mismatch cannot commit either", async () => {
    const src = await w.dataset();
    expect(await code(goldenRow(randomUUID(), src, 1))).toBe("EF007");
    const id = randomUUID();
    const mismatch = withTenant(w.ws, async (tx) => {
      await tx.execute(goldenRow(id, src, 2));
      await tx.execute(sql`INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, reference_answer, review_status, reviewed_by, reviewed_at, review_checklist, source_case_id)
        VALUES (${w.ws}, ${id}, 'single_hop', 'Only one case but two promised?', 'x', 'approved', ${w.users.member.id}, now(), '{"questionClear":true}'::jsonb, ${randomUUID()})`);
      await tx.execute(sql`UPDATE eval_datasets SET frozen_at = now() WHERE id = ${id}`);
    });
    await expect(mismatch).rejects.toSatisfy((e) => pgCodeOf(e) === "EF007");
  });

  it("an unreviewed or unapproved case cannot enter a golden dataset (EF003)", async () => {
    const src = await w.dataset();
    const attempt = (insert: (id: string) => ReturnType<typeof sql>) => {
      const id = randomUUID();
      return withTenant(w.ws, async (tx) => { await tx.execute(goldenRow(id, src, 1)); await tx.execute(insert(id)); });
    };
    // pending
    await expect(attempt((id) => sql`INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, reference_answer)
      VALUES (${w.ws}, ${id}, 'single_hop', 'Pending case in a golden set?', 'x')`)).rejects.toSatisfy((e) => pgCodeOf(e) === "EF003");
    // approved by a human, but not a copy of any candidate (no source_case_id)
    await expect(attempt((id) => sql`INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, reference_answer, review_status, reviewed_by, reviewed_at, review_checklist)
      VALUES (${w.ws}, ${id}, 'single_hop', 'Approved but has no origin case?', 'x', 'approved', ${w.users.member.id}, now(), '{"a":true}'::jsonb)`))
      .rejects.toSatisfy((e) => pgCodeOf(e) === "EF003");
  });

  it("a dataset cannot be turned into golden by UPDATE (EF006)", async () => {
    const ds = await w.dataset();
    expect(await code(sql`UPDATE eval_datasets SET kind = 'golden' WHERE id = ${ds}`)).toBe("EF006");
  });
});

describe("tenant isolation of review and freeze", () => {
  it("another workspace sees nothing and changes nothing", async () => {
    const g = await golden();
    const other = await evalWorld();
    expect(await rows(sql`SELECT id FROM eval_cases WHERE id = ${g.caseId}`, other.ws)).toHaveLength(0);
    expect(await rows(sql`UPDATE eval_cases SET review_note = 'x' WHERE id = ${g.sourceCase} RETURNING id`, other.ws)).toHaveLength(0);
    expect(await code(sql`INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, reference_answer)
      VALUES (${w.ws}, ${g.source}, 'single_hop', 'Cross tenant insert attempt?', 'x')`, other.ws)).not.toBe("NO_ERROR");
    const viaApi = await other.app.http.get(`/v1/workspaces/${other.ws}/eval/datasets/${g.id}/export`).set({ Authorization: `Bearer ${other.users.owner.accessToken}` });
    expect(viaApi.status).toBe(404);
  });
});
