import { rateLimit, type RateLimitRequestHandler } from "express-rate-limit";
import type { Request, RequestHandler } from "express";
import type { Config } from "../config/env";

const passthrough: RequestHandler = (_req, _res, next) => next();

const problem = (detail: string) => ({
  type: "urn:assay:problem:rate_limited",
  title: "Too Many Requests",
  status: 429,
  detail,
  code: "rate_limited",
});

function make(windowMs: number, limit: number, extra: Partial<Parameters<typeof rateLimit>[0]> = {}): RateLimitRequestHandler {
  return rateLimit({
    windowMs,
    limit,
    standardHeaders: "draft-7",
    legacyHeaders: false,
    handler: (_req, res) => {
      res.status(429).type("application/problem+json").json(problem("Too many requests. Try again later."));
    },
    ...extra,
  });
}

export interface RateLimiters {
  global: RequestHandler;
  authByIp: RequestHandler;
  loginByEmail: RequestHandler;
}

/**
 * In-memory counters: correct for ONE API process. When the API runs as several replicas, swap the
 * store for Redis (rate-limit-redis) so the limits are shared. The call sites stay identical.
 */
export function createRateLimiters(config: Config): RateLimiters {
  if (!config.RATE_LIMIT_ENABLED) return { global: passthrough, authByIp: passthrough, loginByEmail: passthrough };
  const minute = 60_000;
  const quarter = 15 * minute;
  return {
    global: make(minute, config.RATE_LIMIT_GLOBAL_PER_MIN),
    authByIp: make(quarter, config.RATE_LIMIT_AUTH_PER_15MIN),
    // Counts only FAILED logins per email, so a correct password is never blocked by someone else's guesses.
    loginByEmail: make(quarter, config.RATE_LIMIT_LOGIN_PER_EMAIL_15MIN, {
      skipSuccessfulRequests: true,
      keyGenerator: (req: Request) => {
        const email = typeof req.body?.email === "string" ? req.body.email.trim().toLowerCase() : "";
        return `login:${email.slice(0, 254)}`;
      },
      validate: { keyGeneratorIpFallback: false },
    }),
  };
}
