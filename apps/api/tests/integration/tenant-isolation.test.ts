import { randomUUID, createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { eq, inArray } from "drizzle-orm";
import { closeDb, db } from "../../src/db/client";
import { withTenant } from "../../src/db/withTenant";
import { documents, users, workspaces } from "../../src/db/schema";

// Requires a migrated database and DATABASE_URL pointing at the APP role (not the owner).
const userId = randomUUID();
const wsA = randomUUID();
const wsB = randomUUID();
const sha = (s: string) => createHash("sha256").update(s).digest();

const doc = (workspaceId: string, content: string) => ({
  workspaceId,
  uploadedBy: userId,
  filename: "f.pdf",
  mimeType: "application/pdf",
  sizeBytes: 10,
  contentSha256: sha(content),
  storageKey: `k-${randomUUID()}`,
});

beforeAll(async () => {
  await db.insert(users).values({ id: userId, email: `${userId}@test.dev`, passwordHash: "x", displayName: "T" });
  await db.insert(workspaces).values([
    { id: wsA, name: "A", slug: `a-${wsA}`, createdBy: userId },
    { id: wsB, name: "B", slug: `b-${wsB}`, createdBy: userId },
  ]);
});

afterAll(async () => {
  await db.delete(workspaces).where(inArray(workspaces.id, [wsA, wsB]));
  await db.delete(users).where(eq(users.id, userId));
  await closeDb();
});

describe("tenant isolation through withTenant", () => {
  it("rejects a workspace id that is not a UUID", async () => {
    await expect(withTenant("not-a-uuid", async () => 1)).rejects.toThrow(/UUID/);
  });

  it("tenant B cannot read tenant A's documents", async () => {
    await withTenant(wsA, (tx) => tx.insert(documents).values(doc(wsA, "private")));
    const seenByB = await withTenant(wsB, (tx) => tx.select().from(documents));
    expect(seenByB).toHaveLength(0);
    const seenByA = await withTenant(wsA, (tx) => tx.select().from(documents));
    expect(seenByA).toHaveLength(1);
  });

  it("tenant B cannot write a row that belongs to tenant A", async () => {
    await expect(withTenant(wsB, (tx) => tx.insert(documents).values(doc(wsA, "evil")))).rejects.toThrow();
  });

  it("without withTenant, the app role sees nothing (fails closed)", async () => {
    expect(await db.select().from(documents)).toHaveLength(0);
  });

  it("criterion A1 (DB level): 100 concurrent uploads of identical content create exactly one document", async () => {
    const same = doc(wsB, "identical-bytes");
    const results = await Promise.all(
      Array.from({ length: 100 }, () =>
        withTenant(wsB, (tx) =>
          tx.insert(documents).values({ ...same, storageKey: `k-${randomUUID()}` })
            .onConflictDoNothing().returning({ id: documents.id }),
        ),
      ),
    );
    expect(results.filter((r) => r.length === 1)).toHaveLength(1);
    const rows = await withTenant(wsB, (tx) => tx.select().from(documents));
    expect(rows).toHaveLength(1);
  });
});
