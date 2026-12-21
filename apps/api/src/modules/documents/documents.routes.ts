import { randomUUID } from "node:crypto";
import { Router, type Request } from "express";
import { rateLimit } from "express-rate-limit";
import type { Logger } from "pino";
import type { UploadConfig } from "../../config/uploads";
import { AppError } from "../../lib/errors";
import { requestMeta } from "../../lib/http";
import type { ObjectStorage } from "../../lib/storage";
import { parse } from "../../lib/validate";
import { authenticate } from "../../middleware/authenticate";
import { requirePermission } from "../../middleware/rbac";
import { tenantContext } from "../../middleware/tenantContext";
import type { AccessTokenService } from "../../lib/accessToken";
import type { WorkspaceService } from "../workspaces/workspaces.service";
import { documentIdParams, listDocumentsQuery } from "./documents.schemas";
import type { DocumentService } from "./documents.service";
import { receiveUpload } from "./documents.upload";
import { tempKey } from "./keys";

interface Deps {
  documents: DocumentService;
  workspaces: WorkspaceService;
  tokens: AccessTokenService;
  storage: ObjectStorage;
  config: UploadConfig;
  logger: Logger;
  rateLimitEnabled: boolean;
}

const actorOf = (req: Request) => ({ userId: req.user!.id, meta: requestMeta(req) });

/** Mounted at /v1/workspaces/:ws/documents */
export function documentsRouter(d: Deps): Router {
  const router = Router({ mergeParams: true });
  router.use(authenticate(d.tokens), tenantContext(d.workspaces));
  router.use((_req, res, next) => {
    res.setHeader("Cache-Control", "no-store");
    next();
  });

  // Uploads are expensive, so they get their own per-user limit (blueprint 6.8). Counted only after auth and the permission check.
  const uploadLimiter = d.rateLimitEnabled
    ? rateLimit({
        windowMs: 60_000,
        limit: d.config.RATE_LIMIT_UPLOAD_PER_MIN,
        standardHeaders: "draft-7",
        legacyHeaders: false,
        keyGenerator: (req) => `upload:${req.user?.id ?? "anon"}`,
        validate: { keyGeneratorIpFallback: false },
        handler: (_req, res) => {
          res.status(429).type("application/problem+json").json({
            type: "urn:assay:problem:rate_limited",
            title: "Too Many Requests",
            status: 429,
            detail: "Too many uploads. Try again in a minute.",
            code: "rate_limited",
          });
        },
      })
    : (_req: Request, _res: unknown, next: () => void) => next();

  router.post("/", requirePermission("document:write"), uploadLimiter, async (req, res) => {
    const tenant = req.tenant!;
    const key = tempKey(tenant.workspaceId, randomUUID());
    try {
      const received = await receiveUpload(req, { storage: d.storage, tempKey: key, maxBytes: d.config.maxUploadBytes });
      try {
        const result = await d.documents.finalize(tenant, actorOf(req), received);
        // 202 = accepted for processing, 200 = this exact file already existed
        res.status(result.deduplicated ? 200 : 202).json(result);
      } finally {
        await d.storage.remove(key).catch((err) => d.logger.warn({ err, key }, "could not remove temp upload object (sweeper will)"));
      }
    } catch (err) {
      // The request body may be only partly read: do not reuse this connection.
      if (err instanceof AppError && (err.status === 413 || err.status === 415 || err.status === 400)) res.setHeader("Connection", "close");
      throw err;
    }
  });

  router.get("/", requirePermission("document:read"), async (req, res) => {
    const q = parse(listDocumentsQuery, req.query);
    res.json(await d.documents.list(req.tenant!, q));
  });

  router.get("/:id", requirePermission("document:read"), async (req, res) => {
    const { id } = parse(documentIdParams, req.params);
    res.json(await d.documents.get(req.tenant!, id));
  });

  router.delete("/:id", requirePermission("document:write"), async (req, res) => {
    const { id } = parse(documentIdParams, req.params);
    await d.documents.remove(req.tenant!, actorOf(req), id);
    res.status(204).end();
  });

  router.post("/:id/reindex", requirePermission("document:write"), async (req, res) => {
    const { id } = parse(documentIdParams, req.params);
    res.status(202).json(await d.documents.reindex(req.tenant!, actorOf(req), id));
  });

  return router;
}
