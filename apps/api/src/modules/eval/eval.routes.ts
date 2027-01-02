import { Router, type Request } from "express";
import type { AccessTokenService } from "../../lib/accessToken";
import { requestMeta } from "../../lib/http";
import { parse } from "../../lib/validate";
import { authenticate } from "../../middleware/authenticate";
import { requirePermission } from "../../middleware/rbac";
import { tenantContext } from "../../middleware/tenantContext";
import type { WorkspaceService } from "../workspaces/workspaces.service";
import type { GoldenService } from "./eval.golden";
import {
  approveBody, caseParams, editCaseBody, idParams, listCasesQuery, listDatasetsQuery, promoteBody, rejectBody, reopenBody,
} from "./eval.schemas";
import type { EvalService } from "./eval.service";

const actorOf = (req: Request) => ({ userId: req.user!.id, meta: requestMeta(req) });

/** Mounted at /v1/workspaces/:ws/eval */
export function evalRouter(svc: EvalService, golden: GoldenService, workspaces: WorkspaceService, tokens: AccessTokenService): Router {
  const router = Router({ mergeParams: true });
  router.use(authenticate(tokens), tenantContext(workspaces));
  router.use((_req, res, next) => { res.setHeader("Cache-Control", "no-store"); next(); });

  router.get("/datasets", requirePermission("eval:read"), async (req, res) => {
    res.json(await svc.listDatasets(req.tenant!, parse(listDatasetsQuery, req.query)));
  });
  router.get("/datasets/:id", requirePermission("eval:read"), async (req, res) => {
    res.json(await svc.getDatasetDetail(req.tenant!, parse(idParams, req.params).id));
  });
  router.get("/datasets/:id/cases", requirePermission("eval:read"), async (req, res) => {
    res.json(await svc.listCases(req.tenant!, parse(idParams, req.params).id, parse(listCasesQuery, req.query)));
  });
  router.get("/datasets/:id/cases/:caseId", requirePermission("eval:read"), async (req, res) => {
    const p = parse(caseParams, req.params);
    res.json(await svc.getCaseDetail(req.tenant!, p.id, p.caseId));
  });
  router.patch("/datasets/:id/cases/:caseId", requirePermission("eval:review"), async (req, res) => {
    const p = parse(caseParams, req.params);
    res.json(await svc.editCase(req.tenant!, actorOf(req), p.id, p.caseId, parse(editCaseBody, req.body)));
  });
  router.post("/datasets/:id/cases/:caseId/approve", requirePermission("eval:review"), async (req, res) => {
    const p = parse(caseParams, req.params);
    res.json(await svc.approveCase(req.tenant!, actorOf(req), p.id, p.caseId, parse(approveBody, req.body)));
  });
  router.post("/datasets/:id/cases/:caseId/reject", requirePermission("eval:review"), async (req, res) => {
    const p = parse(caseParams, req.params);
    res.json(await svc.rejectCase(req.tenant!, actorOf(req), p.id, p.caseId, parse(rejectBody, req.body)));
  });
  router.post("/datasets/:id/cases/:caseId/reopen", requirePermission("eval:review"), async (req, res) => {
    const p = parse(caseParams, req.params);
    res.json(await svc.reopenCase(req.tenant!, actorOf(req), p.id, p.caseId, parse(reopenBody, req.body)));
  });
  router.post("/datasets/:id/golden", requirePermission("eval:freeze"), async (req, res) => {
    res.status(201).json(await golden.promote(req.tenant!, actorOf(req), parse(idParams, req.params).id, parse(promoteBody, req.body)));
  });
  router.get("/datasets/:id/export", requirePermission("eval:read"), async (req, res) => {
    const out = await golden.exportGolden(req.tenant!, parse(idParams, req.params).id);
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Content-Disposition", `attachment; filename="${out.filename.replace(/[^A-Za-z0-9._-]/g, "_")}"`);
    res.setHeader("ETag", `"${out.contentSha256}"`);
    res.setHeader("X-Content-SHA256", out.contentSha256);
    res.send(out.text);
  });
  return router;
}
