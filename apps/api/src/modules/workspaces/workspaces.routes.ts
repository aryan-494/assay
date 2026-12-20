import { Router } from "express";
import { requestMeta } from "../../lib/http";
import { parse } from "../../lib/validate";
import { authenticate } from "../../middleware/authenticate";
import { requirePermission } from "../../middleware/rbac";
import { tenantContext } from "../../middleware/tenantContext";
import type { AccessTokenService } from "../../lib/accessToken";
import {
  addMemberSchema,
  createWorkspaceSchema,
  updateMemberSchema,
  updateWorkspaceSchema,
  userIdParamSchema,
} from "./workspaces.schemas";
import type { WorkspaceService } from "./workspaces.service";

export function workspacesRouter(svc: WorkspaceService, tokens: AccessTokenService): Router {
  const router = Router();
  router.use(authenticate(tokens));
  router.use((_req, res, next) => {
    res.setHeader("Cache-Control", "no-store");
    next();
  });

  const actorOf = (req: Parameters<typeof requestMeta>[0]) => ({ userId: req.user!.id, meta: requestMeta(req) });

  router.get("/", async (req, res) => {
    res.json({ workspaces: await svc.list(req.user!.id) });
  });

  router.post("/", async (req, res) => {
    const body = parse(createWorkspaceSchema, req.body);
    res.status(201).json(await svc.create(actorOf(req), body));
  });

  // Everything below is scoped to one workspace the caller must belong to.
  const scoped = Router({ mergeParams: true });
  scoped.use(tenantContext(svc));

  scoped.get("/", requirePermission("workspace:read"), async (req, res) => {
    res.json(await svc.get(req.tenant!));
  });

  scoped.patch("/", requirePermission("workspace:update"), async (req, res) => {
    const body = parse(updateWorkspaceSchema, req.body);
    res.json(await svc.update(req.tenant!, actorOf(req), body));
  });

  scoped.delete("/", requirePermission("workspace:delete"), async (req, res) => {
    await svc.remove(req.tenant!, actorOf(req));
    res.status(204).end();
  });

  scoped.get("/members", requirePermission("workspace:read"), async (req, res) => {
    res.json({ members: await svc.listMembers(req.tenant!) });
  });

  scoped.post("/members", requirePermission("member:manage"), async (req, res) => {
    const body = parse(addMemberSchema, req.body);
    res.status(201).json(await svc.addMember(req.tenant!, actorOf(req), body));
  });

  scoped.patch("/members/:userId", requirePermission("member:manage"), async (req, res) => {
    const { userId } = parse(userIdParamSchema, req.params);
    const body = parse(updateMemberSchema, req.body);
    res.json(await svc.updateMemberRole(req.tenant!, actorOf(req), userId, body.role));
  });

  // Any member may call this to leave; the service enforces the finer rules.
  scoped.delete("/members/:userId", requirePermission("workspace:read"), async (req, res) => {
    const { userId } = parse(userIdParamSchema, req.params);
    await svc.removeMember(req.tenant!, actorOf(req), userId);
    res.status(204).end();
  });

  router.use("/:ws", scoped);
  return router;
}
