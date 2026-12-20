import type { RequestHandler } from "express";
import { ForbiddenError } from "../lib/errors";
import { hasPermission, type Permission } from "../modules/workspaces/permissions";

/** Use after tenantContext. 403 here is safe: the caller is already a confirmed member. */
export const requirePermission =
  (permission: Permission): RequestHandler =>
  (req, _res, next) => {
    const role = req.tenant?.role;
    if (!role || !hasPermission(role, permission)) {
      throw new ForbiddenError(`Your role does not allow this action (${permission}).`);
    }
    next();
  };
