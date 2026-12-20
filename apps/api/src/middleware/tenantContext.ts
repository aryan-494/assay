import type { RequestHandler } from "express";
import { NotFoundError } from "../lib/errors";
import { UnauthorizedError } from "../lib/errors";
import type { WorkspaceService } from "../modules/workspaces/workspaces.service";

/**
 * Resolves `:ws` (id or slug) to a workspace the caller is a member of.
 * Not a member, no such workspace and deleted workspace all give the same 404,
 * so the API never reveals which slugs exist.
 */
export const tenantContext =
  (workspaces: WorkspaceService): RequestHandler =>
  async (req, _res, next) => {
    if (!req.user) throw new UnauthorizedError();
    const ref = req.params["ws"];
    const found = typeof ref === "string" ? await workspaces.resolveMembership(req.user.id, ref) : null;
    if (!found) throw new NotFoundError("Workspace not found.");
    req.tenant = found;
    next();
  };
