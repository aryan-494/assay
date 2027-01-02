import { describe, expect, it } from "vitest";
import {
  ASSIGNABLE_ROLES, PERMISSIONS, ROLES, canGrantRole, canManageMember, canRemoveMember, hasPermission,
  type Permission, type Role,
} from "../../src/modules/workspaces/permissions";

// The blueprint's permission table (section 6.3), written out independently of the implementation.
const EXPECTED: Record<Permission, Role[]> = {
  "workspace:read": ["viewer", "member", "admin", "owner"],
  "document:read": ["viewer", "member", "admin", "owner"],
  "chat:ask": ["member", "admin", "owner"],
  "document:write": ["member", "admin", "owner"],
  "eval:run": ["member", "admin", "owner"],
  // Day 15: reading datasets is open to viewers, reviewing needs a member, freezing a golden dataset needs an admin.
  "eval:read": ["viewer", "member", "admin", "owner"],
  "eval:review": ["member", "admin", "owner"],
  "eval:freeze": ["admin", "owner"],
  "config:manage": ["admin", "owner"],
  "workspace:update": ["admin", "owner"],
  "member:manage": ["admin", "owner"],
  "workspace:delete": ["owner"],
};

describe("permission matrix", () => {
  for (const permission of Object.keys(PERMISSIONS) as Permission[]) {
    for (const role of ROLES) {
      const allowed = EXPECTED[permission].includes(role);
      it(`${role} ${allowed ? "CAN" : "cannot"} ${permission}`, () => {
        expect(hasPermission(role, permission)).toBe(allowed);
      });
    }
  }
});

describe("member management rules", () => {
  it("only owner and admin can grant roles; admin cannot create admins", () => {
    for (const r of ASSIGNABLE_ROLES) expect(canGrantRole("owner", r)).toBe(true);
    expect(canGrantRole("admin", "admin")).toBe(false);
    expect(canGrantRole("admin", "member")).toBe(true);
    expect(canGrantRole("admin", "viewer")).toBe(true);
    for (const r of ASSIGNABLE_ROLES) {
      expect(canGrantRole("member", r)).toBe(false);
      expect(canGrantRole("viewer", r)).toBe(false);
    }
  });

  it("nobody can manage the owner", () => {
    for (const actor of ROLES) expect(canManageMember(actor, "owner")).toBe(false);
  });

  it("admin manages members and viewers only; owner manages everyone but the owner", () => {
    expect(canManageMember("owner", "admin")).toBe(true);
    expect(canManageMember("admin", "admin")).toBe(false);
    expect(canManageMember("admin", "member")).toBe(true);
    expect(canManageMember("member", "viewer")).toBe(false);
  });

  it("anyone except the owner may leave; the owner can never be removed", () => {
    for (const role of ["viewer", "member", "admin"] as const) expect(canRemoveMember(role, role, true)).toBe(true);
    expect(canRemoveMember("owner", "owner", true)).toBe(false);
    expect(canRemoveMember("viewer", "member", false)).toBe(false);
    expect(canRemoveMember("admin", "admin", false)).toBe(false);
    expect(canRemoveMember("owner", "admin", false)).toBe(true);
  });
});
