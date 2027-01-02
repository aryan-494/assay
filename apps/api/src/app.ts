import cookieParser from "cookie-parser";
import cors from "cors";
import express, { type Express } from "express";
import helmet from "helmet";
import { randomUUID } from "node:crypto";
import { pinoHttp } from "pino-http";
import type { Logger } from "pino";
import type { Config } from "./config/env";
import type { UploadConfig } from "./config/uploads";
import { pool } from "./db/client";
import { createAccessTokenService } from "./lib/accessToken";
import { createPasswordHasher } from "./lib/password";
import type { ObjectStorage } from "./lib/storage";
import { errorHandler, notFoundHandler } from "./middleware/errorHandler";
import { createRateLimiters } from "./middleware/rateLimit";
import { authRouter, meRouter } from "./modules/auth/auth.routes";
import { AuthService } from "./modules/auth/auth.service";
import { documentsRouter } from "./modules/documents/documents.routes";
import { DocumentService } from "./modules/documents/documents.service";
import { JobService } from "./modules/jobs/jobs.service";
import { jobsRouter } from "./modules/jobs/jobs.routes";
import { workspacesRouter } from "./modules/workspaces/workspaces.routes";
import { WorkspaceService } from "./modules/workspaces/workspaces.service";
import { EvalService } from "./modules/eval/eval.service";
import { GoldenService } from "./modules/eval/eval.golden";
import { evalRouter } from "./modules/eval/eval.routes";
import { chatRouter } from "./modules/chat/chat.routes";
import type { ChatRuntime } from "./modules/chat/chat.runtime";

/** Optional collaborators. Disabled features are not mounted. */
export interface AppDeps {
  uploads?: { config: UploadConfig; storage: ObjectStorage };
  chat?: ChatRuntime;
}

export interface AppContext {
  app: Express;
  auth: AuthService;
  workspaces: WorkspaceService;
  documents?: DocumentService;
}

const REQUEST_ID_RE = /^[A-Za-z0-9._-]{8,64}$/;

/** Builds the Express app. Pure function of its inputs, so tests can create as many as they like. */
export function createApp(config: Config, logger: Logger, deps: AppDeps = {}): AppContext {
  const app = express();
  app.disable("x-powered-by");
  if (config.TRUST_PROXY_HOPS > 0) app.set("trust proxy", config.TRUST_PROXY_HOPS);

  const hasher = createPasswordHasher({ memoryCost: config.ARGON2_MEMORY_KIB, timeCost: config.ARGON2_TIME_COST });
  const tokens = createAccessTokenService({ secret: config.JWT_ACCESS_SECRET, ttlSeconds: config.JWT_ACCESS_TTL });
  const auth = new AuthService({ hasher, tokens, refreshTtlDays: config.REFRESH_TTL_DAYS, logger });
  const workspaces = new WorkspaceService();
  const limits = createRateLimiters(config);
  const documents = deps.uploads ? new DocumentService(deps.uploads.storage, deps.uploads.config, logger) : undefined;

  // 1. request id + structured logging (never logs bodies, tokens or cookies)
  app.use(
    pinoHttp({
      logger,
      genReqId: (req, res) => {
        const incoming = req.headers["x-request-id"];
        const id = typeof incoming === "string" && REQUEST_ID_RE.test(incoming) ? incoming : randomUUID();
        res.setHeader("X-Request-Id", id);
        return id;
      },
      autoLogging: { ignore: (req) => req.url === "/healthz" || req.url === "/readyz" },
      customLogLevel: (_req, res, err) => (err || res.statusCode >= 500 ? "error" : res.statusCode >= 400 ? "warn" : "info"),
      customProps: (req) => ({
        userId: (req as express.Request).user?.id,
        workspaceId: (req as express.Request).tenant?.workspaceId,
      }),
      serializers: {
        req: (req) => ({ id: req.id, method: req.method, url: String(req.url).split("?")[0] }),
        res: (res) => ({ statusCode: res.statusCode }),
      },
    }),
  );

  // 2. security headers + CORS allow-list
  app.use(helmet());
  app.use(
    cors({
      origin: config.CORS_ORIGINS,
      credentials: true,
      methods: ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
      allowedHeaders: ["Authorization", "Content-Type", "X-Requested-With", "X-Request-Id", "Idempotency-Key"],
      exposedHeaders: ["X-Request-Id", "RateLimit", "RateLimit-Policy", "Retry-After"],
      maxAge: 600,
    }),
  );

  // 3. health endpoints (no auth, no rate limit)
  app.get("/healthz", (_req, res) => {
    res.json({ status: "ok" });
  });
  app.get("/readyz", async (_req, res) => {
    try {
      await pool.query("SELECT 1");
    } catch {
      return void res.status(503).json({ status: "not_ready", checks: { postgres: "down" } });
    }
    const checks: Record<string, "ok" | "down"> = { postgres: "ok" };
    if (deps.uploads) {
      try { await deps.uploads.storage.ping(); checks.storage = "ok"; }
      catch { checks.storage = "down"; }
    }
    if (deps.chat) {
      try { checks.ai = await deps.chat.ready() ? "ok" : "down"; }
      catch { checks.ai = "down"; }
    }
    const ready = Object.values(checks).every(v => v === "ok");
    res.status(ready ? 200 : 503).json({ status: ready ? "ready" : "not_ready", checks });
  });

  // 4. rate limit, body parsing, cookies
  app.use(limits.global);
  app.use(express.json({ limit: "100kb" })); // JSON endpoints only; uploads get their own parser later
  app.use(cookieParser());

  // 5. routes
  app.use("/v1/auth", authRouter({ config, auth, tokens, limits }));
  app.use("/v1/me", meRouter({ auth, tokens }));
  if (deps.uploads && documents) {
    // Mounted BEFORE the workspaces router: both share the /v1/workspaces/:ws prefix.
    app.use(
      "/v1/workspaces/:ws/documents",
      documentsRouter({
        documents, workspaces, tokens, logger,
        storage: deps.uploads.storage,
        config: deps.uploads.config,
        rateLimitEnabled: config.RATE_LIMIT_ENABLED,
      }),
    );
    app.use("/v1/workspaces/:ws/jobs", jobsRouter(new JobService(), workspaces, tokens));
    // Evidence checks read parsed document text, so the evaluation API needs the same object storage as uploads.
    const evalService = new EvalService(deps.uploads.storage, logger);
    app.use("/v1/workspaces/:ws/eval", evalRouter(evalService, new GoldenService(evalService), workspaces, tokens));
  }
  if (deps.chat) {
    app.use("/v1/workspaces/:ws/conversations", chatRouter({
      ...deps.chat, workspaces, tokens, rateLimitEnabled: config.RATE_LIMIT_ENABLED,
    }));
  }
  app.use("/v1/workspaces", workspacesRouter(workspaces, tokens));

  app.use(notFoundHandler);
  app.use(errorHandler);
  return { app, auth, workspaces, ...(documents ? { documents } : {}) };
}
