import cookieParser from "cookie-parser";
import cors from "cors";
import express, { type Express } from "express";
import helmet from "helmet";
import { randomUUID } from "node:crypto";
import { pinoHttp } from "pino-http";
import type { Logger } from "pino";
import type { Config } from "./config/env";
import { pool } from "./db/client";
import { createAccessTokenService } from "./lib/accessToken";
import { createPasswordHasher } from "./lib/password";
import { errorHandler, notFoundHandler } from "./middleware/errorHandler";
import { createRateLimiters } from "./middleware/rateLimit";
import { authRouter, meRouter } from "./modules/auth/auth.routes";
import { AuthService } from "./modules/auth/auth.service";
import { workspacesRouter } from "./modules/workspaces/workspaces.routes";
import { WorkspaceService } from "./modules/workspaces/workspaces.service";

export interface AppContext {
  app: Express;
  auth: AuthService;
  workspaces: WorkspaceService;
}

const REQUEST_ID_RE = /^[A-Za-z0-9._-]{8,64}$/;

/** Builds the Express app. Pure function of its inputs, so tests can create as many as they like. */
export function createApp(config: Config, logger: Logger): AppContext {
  const app = express();
  app.disable("x-powered-by");
  if (config.TRUST_PROXY_HOPS > 0) app.set("trust proxy", config.TRUST_PROXY_HOPS);

  const hasher = createPasswordHasher({ memoryCost: config.ARGON2_MEMORY_KIB, timeCost: config.ARGON2_TIME_COST });
  const tokens = createAccessTokenService({ secret: config.JWT_ACCESS_SECRET, ttlSeconds: config.JWT_ACCESS_TTL });
  const auth = new AuthService({ hasher, tokens, refreshTtlDays: config.REFRESH_TTL_DAYS, logger });
  const workspaces = new WorkspaceService();
  const limits = createRateLimiters(config);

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
      res.json({ status: "ready", checks: { postgres: "ok" } });
    } catch {
      res.status(503).json({ status: "not_ready", checks: { postgres: "down" } });
    }
  });

  // 4. rate limit, body parsing, cookies
  app.use(limits.global);
  app.use(express.json({ limit: "100kb" })); // JSON endpoints only; uploads get their own parser later
  app.use(cookieParser());

  // 5. routes
  app.use("/v1/auth", authRouter({ config, auth, tokens, limits }));
  app.use("/v1/me", meRouter({ auth, tokens }));
  app.use("/v1/workspaces", workspacesRouter(workspaces, tokens));

  app.use(notFoundHandler);
  app.use(errorHandler);
  return { app, auth, workspaces };
}
