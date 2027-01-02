/** Role-based access control. One table, one place. Mirrors blueprint section 6.3. */
export const ROLES = ["viewer", "member", "admin", "owner"] as const;
export type Role = (typeof ROLES)[number];

const RANK: Record<Role, number> = { viewer: 0, member: 1, admin: 2, owner: 3 };

/** Each permission maps to the LOWEST role that has it. */
export const PERMISSIONS = {
  "workspace:read": "viewer",
  "document:read": "viewer",
  "chat:ask": "member",
  "document:write": "member",
  "eval:run": "member",
  "eval:read": "viewer", // dataset list, cases, evidence, golden export
  "eval:review": "member", // edit, approve, reject, reopen candidate cases
  "eval:freeze": "admin", // promote approved cases into an immutable golden dataset
  "config:manage": "admin", // index configs, budgets
  "workspace:update": "admin",
  "member:manage": "admin",
  "workspace:delete": "owner",
} as const satisfies Record<string, Role>;

export type Permission = keyof typeof PERMISSIONS;

export const hasPermission = (role: Role, permission: Permission): boolean =>
  RANK[role] >= RANK[PERMISSIONS[permission]];

/** Roles that can be handed out through the API. `owner` is set only when a workspace is created. */
export const ASSIGNABLE_ROLES = ["admin", "member", "viewer"] as const;
export type AssignableRole = (typeof ASSIGNABLE_ROLES)[number];

/**
 * Who may give someone `newRole`?
 *  - the owner can grant admin, member or viewer
 *  - an admin can grant member or viewer (an admin cannot create more admins)
 */
export function canGrantRole(actor: Role, newRole: AssignableRole): boolean {
  if (actor === "owner") return true;
  if (actor === "admin") return newRole === "member" || newRole === "viewer";
  return false;
}

/** Who may change or remove a member who currently has `target` role? The owner can never be touched. */
export function canManageMember(actor: Role, target: Role): boolean {
  if (target === "owner") return false;
  if (actor === "owner") return true;
  if (actor === "admin") return target === "member" || target === "viewer";
  return false;
}

/** Removing a member: anyone except the owner may leave on their own; otherwise manage rules apply. */
export function canRemoveMember(actor: Role, target: Role, isSelf: boolean): boolean {
  if (target === "owner") return false;
  if (isSelf) return true;
  return canManageMember(actor, target);
}
