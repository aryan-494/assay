import { Router } from "express";
import { z } from "zod";
import { parse } from "../../lib/validate";
import { authenticate } from "../../middleware/authenticate";
import { requirePermission } from "../../middleware/rbac";
import { tenantContext } from "../../middleware/tenantContext";
import type { AccessTokenService } from "../../lib/accessToken";
import type { WorkspaceService } from "../workspaces/workspaces.service";
import type { JobService } from "./jobs.service";

const idParams = z.object({ id: z.uuid() });

/** Mounted at /v1/workspaces/:ws/jobs */
export function jobsRouter(jobs: JobService, workspaces: WorkspaceService, tokens: AccessTokenService): Router {
  const router = Router({ mergeParams: true });
  router.use(authenticate(tokens), tenantContext(workspaces));

  // Progress polling for an upload or reindex.
  router.get("/:id", requirePermission("document:read"), async (req, res) => {
    const { id } = parse(idParams, req.params);
    res.setHeader("Cache-Control", "no-store");
    res.json(await jobs.get(req.tenant!, id));
  });
  return router;
}
