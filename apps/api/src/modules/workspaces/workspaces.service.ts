import { randomBytes } from "node:crypto";
import { and, asc, eq, isNull, sql } from "drizzle-orm";
import { db, type Tx } from "../../db/client";
import { isUniqueViolation } from "../../db/errors";
import { auditLog, users, workspaceMembers, workspaces } from "../../db/schema";
import { isUuid, setTenant } from "../../db/withTenant";
import { ConflictError, ForbiddenError, NotFoundError } from "../../lib/errors";
import { iso, type RequestMeta } from "../../lib/http";
import type { AddMemberInput, CreateWorkspaceInput, UpdateWorkspaceInput } from "./workspaces.schemas";
import { canGrantRole, canManageMember, canRemoveMember, type AssignableRole, type Role } from "./permissions";

export interface TenantContext {
  workspaceId: string;
  slug: string;
  name: string;
  role: Role;
}

interface Actor {
  userId: string;
  meta: RequestMeta;
}

export function slugify(name: string): string {
  const base = name
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 32)
    .replace(/-+$/g, "");
  return base.length >= 3 ? base : `workspace-${base}`.replace(/-+$/g, "").padEnd(3, "x");
}

type WorkspaceRow = typeof workspaces.$inferSelect;
const view = (w: WorkspaceRow, role: Role) => ({
  id: w.id,
  name: w.name,
  slug: w.slug,
  role,
  settings: w.settings as { daily_budget_usd?: number },
  createdAt: iso(w.createdAt),
});

export class WorkspaceService {
  // ------------------------------------------------------------ tenant resolution

  /** Accepts a workspace id or slug. Returns null for "no such workspace", "deleted" and "not a member" alike. */
  async resolveMembership(userId: string, ref: string): Promise<TenantContext | null> {
    const byId = isUuid(ref);
    const [row] = await db
      .select({ id: workspaces.id, slug: workspaces.slug, name: workspaces.name, role: workspaceMembers.role })
      .from(workspaceMembers)
      .innerJoin(workspaces, eq(workspaces.id, workspaceMembers.workspaceId))
      .where(
        and(
          eq(workspaceMembers.userId, userId),
          isNull(workspaces.deletedAt),
          byId ? eq(workspaces.id, ref) : eq(workspaces.slug, ref.toLowerCase()),
        ),
      )
      .limit(1);
    return row ? { workspaceId: row.id, slug: row.slug, name: row.name, role: row.role as Role } : null;
  }

  // ------------------------------------------------------------ workspaces

  async list(userId: string) {
    const rows = await db
      .select({ w: workspaces, role: workspaceMembers.role })
      .from(workspaceMembers)
      .innerJoin(workspaces, eq(workspaces.id, workspaceMembers.workspaceId))
      .where(and(eq(workspaceMembers.userId, userId), isNull(workspaces.deletedAt)))
      .orderBy(asc(workspaces.name));
    return rows.map((r) => view(r.w, r.role as Role));
  }

  async create(actor: Actor, input: CreateWorkspaceInput) {
    const userChoseSlug = input.slug !== undefined;
    let slug = input.slug ?? slugify(input.name);

    for (let attempt = 0; attempt < 5; attempt++) {
      try {
        return await db.transaction(async (tx) => {
          const [ws] = await tx
            .insert(workspaces)
            .values({ name: input.name, slug, createdBy: actor.userId })
            .returning();
          await tx.insert(workspaceMembers).values({ workspaceId: ws!.id, userId: actor.userId, role: "owner" });
          await this.audit(tx, ws!.id, actor, "workspace.create", "workspace", ws!.id, { slug });
          return view(ws!, "owner");
        });
      } catch (err) {
        if (!isUniqueViolation(err, "workspaces_slug_key")) throw err;
        if (userChoseSlug) throw new ConflictError("slug_taken", "That workspace slug is already in use.");
        slug = `${slugify(input.name).slice(0, 30)}-${randomBytes(2).toString("hex")}`; // generated slug collided: retry with a suffix
      }
    }
    throw new ConflictError("slug_taken", "Could not generate a free slug. Please choose one.");
  }

  async get(ctx: TenantContext) {
    const [ws] = await db.select().from(workspaces).where(eq(workspaces.id, ctx.workspaceId)).limit(1);
    if (!ws) throw new NotFoundError("Workspace not found.");
    return view(ws, ctx.role);
  }

  async update(ctx: TenantContext, actor: Actor, input: UpdateWorkspaceInput) {
    return db.transaction(async (tx) => {
      await setTenant(tx, ctx.workspaceId);
      const patch: Record<string, unknown> = {};
      if (input.name !== undefined) patch["name"] = input.name;
      if (input.dailyBudgetUsd !== undefined) {
        // Merge into the jsonb document instead of replacing it, so other settings survive.
        patch["settings"] =
          input.dailyBudgetUsd === null
            ? sql`${workspaces.settings} - 'daily_budget_usd'`
            : sql`${workspaces.settings} || jsonb_build_object('daily_budget_usd', ${input.dailyBudgetUsd}::numeric)`;
      }
      const [ws] = await tx.update(workspaces).set(patch).where(eq(workspaces.id, ctx.workspaceId)).returning();
      await this.audit(tx, ctx.workspaceId, actor, "workspace.update", "workspace", ctx.workspaceId, {
        fields: Object.keys(input),
      });
      return view(ws!, ctx.role);
    });
  }

  /** Soft delete: the row and its data stay until a retention job removes them. */
  async remove(ctx: TenantContext, actor: Actor): Promise<void> {
    await db.transaction(async (tx) => {
      await setTenant(tx, ctx.workspaceId);
      await tx.update(workspaces).set({ deletedAt: sql`now()` }).where(eq(workspaces.id, ctx.workspaceId));
      await this.audit(tx, ctx.workspaceId, actor, "workspace.delete", "workspace", ctx.workspaceId, {});
    });
  }

  // ------------------------------------------------------------ members

  async listMembers(ctx: TenantContext) {
    const rows = await db
      .select({
        userId: users.id,
        email: users.email,
        displayName: users.displayName,
        role: workspaceMembers.role,
        joinedAt: workspaceMembers.createdAt,
      })
      .from(workspaceMembers)
      .innerJoin(users, eq(users.id, workspaceMembers.userId))
      .where(eq(workspaceMembers.workspaceId, ctx.workspaceId))
      .orderBy(asc(workspaceMembers.createdAt));
    return rows.map((r) => ({ ...r, joinedAt: iso(r.joinedAt) }));
  }

  async addMember(ctx: TenantContext, actor: Actor, input: AddMemberInput) {
    if (!canGrantRole(ctx.role, input.role)) {
      throw new ForbiddenError(`A ${ctx.role} cannot grant the ${input.role} role.`);
    }
    const [target] = await db.select().from(users).where(eq(users.email, input.email)).limit(1);
    if (!target || target.disabledAt) {
      throw new NotFoundError("No active user with that email. They must register first.");
    }
    return db.transaction(async (tx) => {
      await setTenant(tx, ctx.workspaceId);
      try {
        await tx.insert(workspaceMembers).values({ workspaceId: ctx.workspaceId, userId: target.id, role: input.role });
      } catch (err) {
        if (isUniqueViolation(err, "workspace_members_pkey")) {
          throw new ConflictError("already_member", "That user is already a member of this workspace.");
        }
        throw err;
      }
      await this.audit(tx, ctx.workspaceId, actor, "member.add", "user", target.id, { role: input.role });
      return { userId: target.id, email: target.email, displayName: target.displayName, role: input.role };
    });
  }

  async updateMemberRole(ctx: TenantContext, actor: Actor, targetUserId: string, newRole: AssignableRole) {
    return db.transaction(async (tx) => {
      await setTenant(tx, ctx.workspaceId);
      const current = await this.memberRole(tx, ctx.workspaceId, targetUserId, true);
      if (!current) throw new NotFoundError("Member not found.");
      if (!canManageMember(ctx.role, current) || !canGrantRole(ctx.role, newRole)) {
        throw new ForbiddenError(`A ${ctx.role} cannot change a ${current} to ${newRole}.`);
      }
      await tx
        .update(workspaceMembers)
        .set({ role: newRole })
        .where(and(eq(workspaceMembers.workspaceId, ctx.workspaceId), eq(workspaceMembers.userId, targetUserId)));
      await this.audit(tx, ctx.workspaceId, actor, "member.update", "user", targetUserId, { from: current, to: newRole });
      return { userId: targetUserId, role: newRole };
    });
  }

  async removeMember(ctx: TenantContext, actor: Actor, targetUserId: string) {
    await db.transaction(async (tx) => {
      await setTenant(tx, ctx.workspaceId);
      const current = await this.memberRole(tx, ctx.workspaceId, targetUserId, true);
      if (!current) throw new NotFoundError("Member not found.");
      if (!canRemoveMember(ctx.role, current, targetUserId === actor.userId)) {
        throw new ForbiddenError(
          current === "owner"
            ? "The owner cannot be removed. Delete the workspace instead."
            : `A ${ctx.role} cannot remove a ${current}.`,
        );
      }
      await tx
        .delete(workspaceMembers)
        .where(and(eq(workspaceMembers.workspaceId, ctx.workspaceId), eq(workspaceMembers.userId, targetUserId)));
      await this.audit(tx, ctx.workspaceId, actor, "member.remove", "user", targetUserId, {
        role: current,
        self: targetUserId === actor.userId,
      });
    });
  }

  // ------------------------------------------------------------ internals

  /** Row lock (FOR UPDATE) so two concurrent role changes cannot interleave. */
  private async memberRole(tx: Tx, workspaceId: string, userId: string, lock: boolean): Promise<Role | null> {
    const q = tx
      .select({ role: workspaceMembers.role })
      .from(workspaceMembers)
      .where(and(eq(workspaceMembers.workspaceId, workspaceId), eq(workspaceMembers.userId, userId)));
    const [row] = lock ? await q.for("update") : await q;
    return (row?.role as Role | undefined) ?? null;
  }

  /** audit_log is under row-level security: the transaction must already be scoped with setTenant. */
  private async audit(
    tx: Tx,
    workspaceId: string,
    actor: Actor,
    action: string,
    entityType: string,
    entityId: string,
    metadata: Record<string, unknown>,
  ) {
    await setTenant(tx, workspaceId);
    await tx.insert(auditLog).values({
      workspaceId,
      actorUserId: actor.userId,
      action,
      entityType,
      entityId,
      metadata,
      ip: actor.meta.ip,
    });
  }
}
