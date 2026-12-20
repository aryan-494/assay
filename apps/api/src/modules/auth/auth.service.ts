import { randomUUID } from "node:crypto";
import { and, eq, isNull, lt, or, sql } from "drizzle-orm";
import type { Logger } from "pino";
import { db, type Tx } from "../../db/client";
import { isUniqueViolation } from "../../db/errors";
import { refreshTokens, users, workspaceMembers, workspaces } from "../../db/schema";
import type { AccessTokenService } from "../../lib/accessToken";
import { randomToken, sha256 } from "../../lib/crypto";
import { ConflictError, ForbiddenError, UnauthorizedError } from "../../lib/errors";
import { iso, type RequestMeta } from "../../lib/http";
import type { PasswordHasher } from "../../lib/password";
import type { ChangePasswordInput, LoginInput, RegisterInput } from "./auth.schemas";

export interface PublicUser {
  id: string;
  email: string;
  displayName: string;
}

export interface Session {
  accessToken: string;
  tokenType: "Bearer";
  expiresIn: number;
  user: PublicUser;
  /** Goes into the HttpOnly cookie. Never put it in the JSON response. */
  refreshToken: string;
  refreshExpiresAt: Date;
}

type UserRow = typeof users.$inferSelect;
const publicUser = (u: Pick<UserRow, "id" | "email" | "displayName">): PublicUser => ({
  id: u.id,
  email: u.email,
  displayName: u.displayName,
});

type RefreshOutcome =
  | { kind: "ok"; user: UserRow; newToken: string; expiresAt: Date }
  | { kind: "invalid" }
  | { kind: "expired" }
  | { kind: "reuse"; userId: string; familyId: string }
  | { kind: "disabled" };

export interface AuthDeps {
  hasher: PasswordHasher;
  tokens: AccessTokenService;
  refreshTtlDays: number;
  logger: Logger;
}

export class AuthService {
  constructor(private readonly deps: AuthDeps) {}

  // ---------------------------------------------------------------- register / login

  async register(input: RegisterInput, meta: RequestMeta): Promise<Session> {
    const passwordHash = await this.deps.hasher.hash(input.password); // CPU work happens outside any transaction
    let user: UserRow;
    try {
      [user] = (await db
        .insert(users)
        .values({ email: input.email, passwordHash, displayName: input.displayName })
        .returning()) as [UserRow];
    } catch (err) {
      // The unique constraint is the only race-free way to detect a duplicate email.
      if (isUniqueViolation(err, "users_email_key")) {
        throw new ConflictError("email_taken", "An account with this email already exists.");
      }
      throw err;
    }
    return this.startSession(db, user, randomUUID(), meta);
  }

  async login(input: LoginInput, meta: RequestMeta): Promise<Session> {
    const [user] = await db.select().from(users).where(eq(users.email, input.email)).limit(1);
    if (!user) {
      await this.deps.hasher.verifyDummy(input.password); // same cost as a real check
      throw invalidCredentials();
    }
    if (!(await this.deps.hasher.verify(user.passwordHash, input.password))) throw invalidCredentials();
    if (user.disabledAt) throw new ForbiddenError("This account has been disabled.", "account_disabled");

    // Transparent upgrade: if hashing settings were strengthened, re-hash now that we hold the plaintext.
    if (this.deps.hasher.needsRehash(user.passwordHash)) {
      const upgraded = await this.deps.hasher.hash(input.password);
      await db.update(users).set({ passwordHash: upgraded }).where(eq(users.id, user.id));
    }
    return this.startSession(db, user, randomUUID(), meta);
  }

  // ---------------------------------------------------------------- refresh / logout

  /**
   * Rotates a refresh token. See blueprint 6.4.
   * The transaction RETURNS an outcome instead of throwing, so that revoking a family on reuse is
   * committed even though the caller receives a 401.
   */
  async refresh(rawToken: string, meta: RequestMeta): Promise<Session> {
    const hash = sha256(rawToken);
    const now = new Date();

    const outcome = await db.transaction(async (tx): Promise<RefreshOutcome> => {
      // FOR UPDATE: two parallel refreshes with the same token are serialised; the second sees it revoked.
      const [row] = await tx.select().from(refreshTokens).where(eq(refreshTokens.tokenHash, hash)).for("update");
      if (!row) return { kind: "invalid" };

      if (row.revokedAt) {
        await this.revokeFamily(tx, row.familyId);
        return { kind: "reuse", userId: row.userId, familyId: row.familyId };
      }
      if (new Date(row.expiresAt) <= now) return { kind: "expired" };

      const [user] = await tx.select().from(users).where(eq(users.id, row.userId)).limit(1);
      if (!user || user.disabledAt) {
        await this.revokeFamily(tx, row.familyId);
        return { kind: "disabled" };
      }

      const newToken = randomToken();
      const expiresAt = this.refreshExpiry();
      const [child] = await tx
        .insert(refreshTokens)
        .values({
          userId: user.id,
          familyId: row.familyId,
          tokenHash: sha256(newToken),
          expiresAt: expiresAt.toISOString(),
          userAgent: meta.userAgent,
          ip: meta.ip,
        })
        .returning({ id: refreshTokens.id });
      await tx
        .update(refreshTokens)
        .set({ revokedAt: now.toISOString(), replacedBy: child!.id })
        .where(eq(refreshTokens.id, row.id));
      return { kind: "ok", user, newToken, expiresAt };
    });

    switch (outcome.kind) {
      case "ok": {
        const access = await this.deps.tokens.sign(outcome.user.id);
        return {
          accessToken: access.token,
          tokenType: "Bearer",
          expiresIn: access.expiresIn,
          user: publicUser(outcome.user),
          refreshToken: outcome.newToken,
          refreshExpiresAt: outcome.expiresAt,
        };
      }
      case "reuse":
        // A rotated-out token came back: either a thief or a stolen copy. The whole family is already revoked.
        this.deps.logger.warn(
          { event: "refresh_token_reuse", userId: outcome.userId, familyId: outcome.familyId },
          "refresh token reuse detected; session family revoked",
        );
        throw new UnauthorizedError("refresh_reuse_detected", "This session is no longer valid. Please sign in again.");
      case "expired":
        throw new UnauthorizedError("refresh_expired", "The session has expired. Please sign in again.");
      case "disabled":
        throw new UnauthorizedError("invalid_refresh", "The session is not valid. Please sign in again.");
      default:
        throw new UnauthorizedError("invalid_refresh", "The session is not valid. Please sign in again.");
    }
  }

  /** Ends one login session (the whole token family). Idempotent: unknown tokens are ignored. */
  async logout(rawToken: string | undefined): Promise<void> {
    if (!rawToken) return;
    await db.transaction(async (tx) => {
      const [row] = await tx
        .select({ familyId: refreshTokens.familyId })
        .from(refreshTokens)
        .where(eq(refreshTokens.tokenHash, sha256(rawToken)))
        .limit(1);
      if (row) await this.revokeFamily(tx, row.familyId);
    });
  }

  // ---------------------------------------------------------------- password change / profile

  /** Verifies the current password, sets the new one, kills EVERY session of the user, starts a fresh one. */
  async changePassword(userId: string, input: ChangePasswordInput, meta: RequestMeta): Promise<Session> {
    const [user] = await db.select().from(users).where(eq(users.id, userId)).limit(1);
    if (!user || user.disabledAt) throw new UnauthorizedError("invalid_token", "The access token is invalid.");
    if (!(await this.deps.hasher.verify(user.passwordHash, input.currentPassword))) {
      throw new ForbiddenError("The current password is incorrect.", "wrong_password");
    }
    if (input.currentPassword === input.newPassword) {
      throw new ConflictError("password_unchanged", "The new password must differ from the current one.");
    }
    const newHash = await this.deps.hasher.hash(input.newPassword);

    return db.transaction(async (tx) => {
      await tx.update(users).set({ passwordHash: newHash }).where(eq(users.id, userId));
      await tx
        .update(refreshTokens)
        .set({ revokedAt: new Date().toISOString() })
        .where(and(eq(refreshTokens.userId, userId), isNull(refreshTokens.revokedAt)));
      return this.startSession(tx, user, randomUUID(), meta);
    });
  }

  async getProfile(userId: string) {
    const [user] = await db.select().from(users).where(eq(users.id, userId)).limit(1);
    if (!user || user.disabledAt) throw new UnauthorizedError("invalid_token", "The access token is invalid.");
    const memberships = await db
      .select({
        id: workspaces.id,
        name: workspaces.name,
        slug: workspaces.slug,
        role: workspaceMembers.role,
      })
      .from(workspaceMembers)
      .innerJoin(workspaces, eq(workspaces.id, workspaceMembers.workspaceId))
      .where(and(eq(workspaceMembers.userId, userId), isNull(workspaces.deletedAt)))
      .orderBy(workspaces.name);
    return { ...publicUser(user), createdAt: iso(user.createdAt), workspaces: memberships };
  }

  // ---------------------------------------------------------------- housekeeping

  /** Deletes tokens that expired more than `graceDays` ago (kept briefly so reuse of an old token is still detected). */
  async purgeExpired(graceDays = 7): Promise<number> {
    const cutoff = new Date(Date.now() - graceDays * 86_400_000).toISOString();
    const rows = await db
      .delete(refreshTokens)
      .where(or(lt(refreshTokens.expiresAt, cutoff), lt(refreshTokens.revokedAt, cutoff)))
      .returning({ id: refreshTokens.id });
    return rows.length;
  }

  // ---------------------------------------------------------------- internals

  private refreshExpiry(): Date {
    return new Date(Date.now() + this.deps.refreshTtlDays * 86_400_000);
  }

  private async revokeFamily(tx: Tx, familyId: string): Promise<void> {
    await tx
      .update(refreshTokens)
      .set({ revokedAt: sql`now()` })
      .where(and(eq(refreshTokens.familyId, familyId), isNull(refreshTokens.revokedAt)));
  }

  private async startSession(
    executor: Pick<Tx, "insert">,
    user: UserRow,
    familyId: string,
    meta: RequestMeta,
  ): Promise<Session> {
    const refreshToken = randomToken();
    const refreshExpiresAt = this.refreshExpiry();
    await executor.insert(refreshTokens).values({
      userId: user.id,
      familyId,
      tokenHash: sha256(refreshToken),
      expiresAt: refreshExpiresAt.toISOString(),
      userAgent: meta.userAgent,
      ip: meta.ip,
    });
    const access = await this.deps.tokens.sign(user.id);
    return {
      accessToken: access.token,
      tokenType: "Bearer",
      expiresIn: access.expiresIn,
      user: publicUser(user),
      refreshToken,
      refreshExpiresAt,
    };
  }
}

function invalidCredentials(): UnauthorizedError {
  return new UnauthorizedError("invalid_credentials", "Email or password is incorrect.");
}
