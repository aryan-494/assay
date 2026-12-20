import { randomUUID } from "node:crypto";
import { eq } from "drizzle-orm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { closeDb, db } from "../../src/db/client";
import { auditLog, workspaceMembers, workspaces } from "../../src/db/schema";
import { withTenant } from "../../src/db/withTenant";
import { bearer, cleanupTestData, makeApp, registerUser, type TestApp, type TestUser } from "../helpers/testApp";

let app: TestApp;
beforeAll(async () => {
  await cleanupTestData();
  app = makeApp();
});
afterAll(async () => {
  await cleanupTestData();
  await closeDb();
});

const create = (u: TestUser, body: object) => app.http.post("/v1/workspaces").set(bearer(u)).send(body);
const auditActions = (workspaceId: string) =>
  withTenant(workspaceId, (tx) => tx.select().from(auditLog).where(eq(auditLog.workspaceId, workspaceId)).orderBy(auditLog.id));

/** Builds a workspace with one user per role. */
async function team() {
  const [owner, admin, member, viewer, outsider] = await Promise.all(
    ["own", "adm", "mem", "vie", "out"].map((t) => registerUser(app, t)),
  ) as [TestUser, TestUser, TestUser, TestUser, TestUser];
  const ws = (await create(owner, { name: "Team Space" })).body;
  for (const [u, role] of [[admin, "admin"], [member, "member"], [viewer, "viewer"]] as const) {
    const r = await app.http.post(`/v1/workspaces/${ws.id}/members`).set(bearer(owner)).send({ email: u.email, role });
    expect(r.status).toBe(201);
  }
  return { ws, owner, admin, member, viewer, outsider };
}

describe("creating and reading workspaces", () => {
  it("creates a workspace, makes the creator its owner and writes an audit row", async () => {
    const u = await registerUser(app, "w1");
    const res = await create(u, { name: "Acme Research" });
    expect(res.status).toBe(201);
    expect(res.body).toMatchObject({ name: "Acme Research", role: "owner", settings: {} });
    expect(res.body.slug).toMatch(/^acme-research/);

    const [m] = await db.select().from(workspaceMembers).where(eq(workspaceMembers.workspaceId, res.body.id));
    expect(m).toMatchObject({ userId: u.id, role: "owner" });
    expect((await auditActions(res.body.id)).map((a) => a.action)).toEqual(["workspace.create"]);
  });

  it("accepts a custom slug, 409s on a taken one, and adds a suffix when an auto slug collides", async () => {
    const a = await registerUser(app, "slugA");
    const b = await registerUser(app, "slugB");
    const slug = `s-${randomUUID().slice(0, 8)}`;
    expect((await create(a, { name: "One", slug })).body.slug).toBe(slug);
    const taken = await create(b, { name: "Two", slug });
    expect(taken.status).toBe(409);
    expect(taken.body.code).toBe("slug_taken");

    const n1 = await create(a, { name: "Collision Name" });
    const n2 = await create(b, { name: "Collision Name" });
    expect(n1.status).toBe(201);
    expect(n2.status).toBe(201);
    expect(n2.body.slug).not.toBe(n1.body.slug);
  });

  it.each([
    ["too short name", { name: "x" }],
    ["UUID-shaped slug", { name: "Valid Name", slug: randomUUID() }],
    ["bad slug characters", { name: "Valid Name", slug: "Has Spaces!" }],
    ["unknown field", { name: "Valid Name", createdBy: "someone" }],
  ])("422 for %s", async (_n, body) => {
    const u = await registerUser(app, "wv");
    expect((await create(u, body)).status).toBe(422);
  });

  it("requires authentication", async () => {
    expect((await app.http.post("/v1/workspaces").send({ name: "Nope Nope" })).status).toBe(401);
    expect((await app.http.get("/v1/workspaces")).status).toBe(401);
  });

  it("lists only the caller's workspaces and addresses them by id or slug", async () => {
    const a = await registerUser(app, "la");
    const b = await registerUser(app, "lb");
    const wa = (await create(a, { name: "Alpha Team" })).body;
    await create(b, { name: "Beta Team" });

    const list = await app.http.get("/v1/workspaces").set(bearer(a));
    expect(list.body.workspaces.map((w: { id: string }) => w.id)).toEqual([wa.id]);
    expect((await app.http.get(`/v1/workspaces/${wa.id}`).set(bearer(a))).body.id).toBe(wa.id);
    expect((await app.http.get(`/v1/workspaces/${wa.slug}`).set(bearer(a))).body.id).toBe(wa.id);
    expect((await app.http.get(`/v1/workspaces/${wa.slug.toUpperCase()}`).set(bearer(a))).status).toBe(200);
    expect((await app.http.get("/v1/me").set(bearer(a))).body.workspaces).toEqual([
      { id: wa.id, name: "Alpha Team", slug: wa.slug, role: "owner" },
    ]);
  });
});

describe("tenant isolation at the API layer", () => {
  it("a non-member gets the SAME 404 as for a workspace that does not exist (no slug leak)", async () => {
    const owner = await registerUser(app, "iso1");
    const stranger = await registerUser(app, "iso2");
    const ws = (await create(owner, { name: "Secret Lab" })).body;

    const real = await app.http.get(`/v1/workspaces/${ws.id}`).set(bearer(stranger));
    const fakeId = await app.http.get(`/v1/workspaces/${randomUUID()}`).set(bearer(stranger));
    const realSlug = await app.http.get(`/v1/workspaces/${ws.slug}`).set(bearer(stranger));
    const fakeSlug = await app.http.get(`/v1/workspaces/no-such-slug-xyz`).set(bearer(stranger));
    for (const r of [real, fakeId, realSlug, fakeSlug]) {
      expect(r.status).toBe(404);
      expect(r.body.code).toBe("not_found");
    }
    expect(real.body.detail).toBe(fakeId.body.detail);
  });

  it("a stranger cannot read members, patch, delete or add members", async () => {
    const { ws, outsider } = await team();
    const base = `/v1/workspaces/${ws.id}`;
    expect((await app.http.get(`${base}/members`).set(bearer(outsider))).status).toBe(404);
    expect((await app.http.patch(base).set(bearer(outsider)).send({ name: "Hacked" })).status).toBe(404);
    expect((await app.http.delete(base).set(bearer(outsider))).status).toBe(404);
    expect((await app.http.post(`${base}/members`).set(bearer(outsider)).send({ email: outsider.email, role: "admin" })).status).toBe(404);
  });

  it("deleting a workspace hides it from everyone, including its former members", async () => {
    const { ws, owner, member } = await team();
    expect((await app.http.delete(`/v1/workspaces/${ws.id}`).set(bearer(owner))).status).toBe(204);
    expect((await app.http.get(`/v1/workspaces/${ws.id}`).set(bearer(owner))).status).toBe(404);
    expect((await app.http.get(`/v1/workspaces/${ws.slug}`).set(bearer(member))).status).toBe(404);
    expect((await app.http.get("/v1/workspaces").set(bearer(owner))).body.workspaces).toEqual([]);
    const [row] = await db.select().from(workspaces).where(eq(workspaces.id, ws.id));
    expect(row!.deletedAt).not.toBeNull(); // soft delete
  });
});

describe("RBAC over HTTP (the blueprint matrix)", () => {
  const cases: Array<{ name: string; call: (c: Awaited<ReturnType<typeof team>>, u: TestUser) => Promise<{ status: number }>; allowed: string[] }> = [
    { name: "GET workspace", allowed: ["owner", "admin", "member", "viewer"], call: (c, u) => app.http.get(`/v1/workspaces/${c.ws.id}`).set(bearer(u)) },
    { name: "GET members", allowed: ["owner", "admin", "member", "viewer"], call: (c, u) => app.http.get(`/v1/workspaces/${c.ws.id}/members`).set(bearer(u)) },
    { name: "PATCH workspace", allowed: ["owner", "admin"], call: (c, u) => app.http.patch(`/v1/workspaces/${c.ws.id}`).set(bearer(u)).send({ dailyBudgetUsd: 5 }) },
    { name: "POST member", allowed: ["owner", "admin"], call: async (c, u) => app.http.post(`/v1/workspaces/${c.ws.id}/members`).set(bearer(u)).send({ email: (await registerUser(app, "np")).email, role: "viewer" }) },
    { name: "DELETE workspace", allowed: ["owner"], call: (c, u) => app.http.delete(`/v1/workspaces/${c.ws.id}`).set(bearer(u)) },
  ];

  for (const c of cases) {
    it(`${c.name}: allowed for ${c.allowed.join("/")}, 403 for the rest`, async () => {
      for (const role of ["viewer", "member", "admin", "owner"] as const) {
        const t = await team(); // fresh team per role so DELETE does not poison the next call
        const res = await c.call(t, t[role]);
        const ok = c.allowed.includes(role);
        if (ok) expect(res.status, `${role} on ${c.name}`).toBeLessThan(300);
        else expect(res.status, `${role} on ${c.name}`).toBe(403);
      }
    });
  }
});

describe("workspace settings", () => {
  it("sets, merges and clears the daily budget, and rejects bad values", async () => {
    const u = await registerUser(app, "bud");
    const ws = (await create(u, { name: "Budget Lab" })).body;
    const patch = (b: object) => app.http.patch(`/v1/workspaces/${ws.id}`).set(bearer(u)).send(b);

    expect((await patch({ dailyBudgetUsd: 12.5 })).body.settings).toEqual({ daily_budget_usd: 12.5 });
    // a rename must not wipe the budget
    const renamed = await patch({ name: "Budget Lab 2" });
    expect(renamed.body).toMatchObject({ name: "Budget Lab 2", settings: { daily_budget_usd: 12.5 } });
    expect((await patch({ dailyBudgetUsd: null })).body.settings).toEqual({});

    for (const bad of [{}, { dailyBudgetUsd: -1 }, { dailyBudgetUsd: "ten" }, { role: "owner" }, { settings: { x: 1 } }, { slug: "new-slug-x" }]) {
      expect((await patch(bad)).status, JSON.stringify(bad)).toBe(422);
    }
    const actions = (await auditActions(ws.id)).map((a) => a.action);
    expect(actions).toEqual(["workspace.create", "workspace.update", "workspace.update", "workspace.update"]);
  });
});

describe("member management", () => {
  it("lists members with roles and never exposes password hashes", async () => {
    const t = await team();
    const res = await app.http.get(`/v1/workspaces/${t.ws.id}/members`).set(bearer(t.viewer));
    expect(res.body.members.map((m: { role: string }) => m.role).sort()).toEqual(["admin", "member", "owner", "viewer"]);
    expect(JSON.stringify(res.body)).not.toMatch(/argon2|password/i);
  });

  it("add: 404 for an unknown email, 409 for an existing member, 422 for role owner, 403 when admin grants admin", async () => {
    const t = await team();
    const add = (u: TestUser, body: object) => app.http.post(`/v1/workspaces/${t.ws.id}/members`).set(bearer(u)).send(body);
    expect((await add(t.owner, { email: "nobody@test.assay", role: "member" })).status).toBe(404);
    expect((await add(t.owner, { email: t.member.email, role: "viewer" })).body.code).toBe("already_member");
    expect((await add(t.owner, { email: t.outsider.email, role: "owner" })).status).toBe(422);
    const adminGrantsAdmin = await add(t.admin, { email: t.outsider.email, role: "admin" });
    expect(adminGrantsAdmin.status).toBe(403);
    expect((await add(t.admin, { email: t.outsider.email, role: "member" })).status).toBe(201);
  });

  it("change role: owner promotes; admin cannot touch admins or promote to admin; the owner is untouchable", async () => {
    const t = await team();
    const patch = (u: TestUser, target: TestUser, role: string) =>
      app.http.patch(`/v1/workspaces/${t.ws.id}/members/${target.id}`).set(bearer(u)).send({ role });
    expect((await patch(t.owner, t.member, "admin")).body).toMatchObject({ role: "admin" });
    expect((await patch(t.admin, t.viewer, "admin")).status).toBe(403); // admin cannot mint admins
    expect((await patch(t.admin, t.member, "viewer")).status).toBe(403); // member is now admin: admin cannot touch admin
    expect((await patch(t.admin, t.owner, "viewer")).status).toBe(403);
    expect((await patch(t.owner, t.owner, "admin")).status).toBe(403); // owner cannot demote self
    expect((await patch(t.owner, t.viewer, "owner")).status).toBe(422);
    expect((await patch(t.owner, t.outsider, "viewer")).status).toBe(404);
    expect((await patch(t.owner, t.viewer, "viewer-plus")).status).toBe(422);
    expect((await patch(t.viewer, t.member, "viewer")).status).toBe(403);
  });

  it("remove: admin removes members, members can leave, the owner cannot be removed", async () => {
    const t = await team();
    const del = (u: TestUser, target: TestUser) => app.http.delete(`/v1/workspaces/${t.ws.id}/members/${target.id}`).set(bearer(u));
    expect((await del(t.viewer, t.member)).status).toBe(403);
    expect((await del(t.admin, t.owner)).status).toBe(403);
    expect((await del(t.owner, t.owner)).status).toBe(403);
    expect((await del(t.admin, t.admin)).status).toBe(204); // leaving
    expect((await del(t.owner, t.viewer)).status).toBe(204);
    expect((await del(t.owner, t.viewer)).status).toBe(404);
    expect((await del(t.member, t.member)).status).toBe(204);
  });

  it("a removed member loses access immediately, even though their access token is still valid", async () => {
    const t = await team();
    expect((await app.http.get(`/v1/workspaces/${t.ws.id}`).set(bearer(t.member))).status).toBe(200);
    await app.http.delete(`/v1/workspaces/${t.ws.id}/members/${t.member.id}`).set(bearer(t.owner));
    expect((await app.http.get(`/v1/workspaces/${t.ws.id}`).set(bearer(t.member))).status).toBe(404);
    expect((await app.http.get("/v1/me").set(bearer(t.member))).body.workspaces).toEqual([]);
  });

  it("a role change takes effect on the very next request", async () => {
    const t = await team();
    const patchName = () => app.http.patch(`/v1/workspaces/${t.ws.id}`).set(bearer(t.member)).send({ name: "Renamed" });
    expect((await patchName()).status).toBe(403);
    await app.http.patch(`/v1/workspaces/${t.ws.id}/members/${t.member.id}`).set(bearer(t.owner)).send({ role: "admin" });
    expect((await patchName()).status).toBe(200);
  });

  it("rejects a non-UUID user id and records every change in the audit log", async () => {
    const t = await team();
    expect((await app.http.patch(`/v1/workspaces/${t.ws.id}/members/not-a-uuid`).set(bearer(t.owner)).send({ role: "viewer" })).status).toBe(422);
    await app.http.patch(`/v1/workspaces/${t.ws.id}/members/${t.viewer.id}`).set(bearer(t.owner)).send({ role: "member" });
    await app.http.delete(`/v1/workspaces/${t.ws.id}/members/${t.viewer.id}`).set(bearer(t.owner));
    const log = await auditActions(t.ws.id);
    expect(log.map((a) => a.action)).toEqual([
      "workspace.create", "member.add", "member.add", "member.add", "member.update", "member.remove",
    ]);
    const update = log.find((a) => a.action === "member.update")!;
    expect(update.metadata).toMatchObject({ from: "viewer", to: "member" });
    expect(update.actorUserId).toBe(t.owner.id);
  });

  it("concurrent adds of the same user produce one membership", async () => {
    const t = await team();
    const results = await Promise.all(
      Array.from({ length: 8 }, () =>
        app.http.post(`/v1/workspaces/${t.ws.id}/members`).set(bearer(t.owner)).send({ email: t.outsider.email, role: "member" }),
      ),
    );
    expect(results.filter((r) => r.status === 201)).toHaveLength(1);
    expect(results.filter((r) => r.status === 409)).toHaveLength(7);
  });
});

describe("audit log is tenant-isolated by row-level security", () => {
  it("one workspace's audit rows are invisible from another workspace's context", async () => {
    const a = await team();
    const b = await team();
    const seenFromB = await withTenant(b.ws.id, (tx) => tx.select().from(auditLog).where(eq(auditLog.workspaceId, a.ws.id)));
    expect(seenFromB).toEqual([]);
    expect((await auditActions(a.ws.id)).length).toBeGreaterThan(0);
  });
});
