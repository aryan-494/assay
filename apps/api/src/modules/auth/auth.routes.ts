import { Router, type CookieOptions, type Response } from "express";
import type { Config } from "../../config/env";
import { requestMeta } from "../../lib/http";
import { parse } from "../../lib/validate";
import { authenticate } from "../../middleware/authenticate";
import type { RateLimiters } from "../../middleware/rateLimit";
import { requireXRequestedWith } from "../../middleware/requireHeader";
import type { AccessTokenService } from "../../lib/accessToken";
import { changePasswordSchema, loginSchema, registerSchema } from "./auth.schemas";
import type { AuthService, Session } from "./auth.service";

export const REFRESH_COOKIE = "assay_rt";
const COOKIE_PATH = "/v1/auth"; // the browser sends the cookie ONLY to the auth endpoints

interface Deps {
  config: Config;
  auth: AuthService;
  tokens: AccessTokenService;
  limits: RateLimiters;
}

export function authRouter({ config, auth, tokens, limits }: Deps): Router {
  const router = Router();

  const cookieBase = (): CookieOptions => ({
    httpOnly: true, // JavaScript cannot read it, so XSS cannot steal it
    secure: config.COOKIE_SECURE,
    sameSite: "strict",
    path: COOKIE_PATH,
  });

  const respond = (res: Response, status: number, session: Session) => {
    res.cookie(REFRESH_COOKIE, session.refreshToken, { ...cookieBase(), expires: session.refreshExpiresAt });
    res.setHeader("Cache-Control", "no-store");
    res.status(status).json({
      accessToken: session.accessToken,
      tokenType: session.tokenType,
      expiresIn: session.expiresIn,
      user: session.user,
    });
  };

  router.post("/register", limits.authByIp, async (req, res) => {
    const body = parse(registerSchema, req.body);
    respond(res, 201, await auth.register(body, requestMeta(req)));
  });

  router.post("/login", limits.authByIp, limits.loginByEmail, async (req, res) => {
    const body = parse(loginSchema, req.body);
    respond(res, 200, await auth.login(body, requestMeta(req)));
  });

  router.post("/refresh", requireXRequestedWith, async (req, res) => {
    const raw = req.cookies?.[REFRESH_COOKIE];
    if (typeof raw !== "string" || raw.length < 20 || raw.length > 200) {
      res.clearCookie(REFRESH_COOKIE, cookieBase());
      res.setHeader("Cache-Control", "no-store");
      res.status(401).type("application/problem+json").json({
        type: "urn:assay:problem:missing_refresh",
        title: "Unauthorized",
        status: 401,
        detail: "No refresh token cookie was sent.",
        code: "missing_refresh",
        requestId: String(req.id ?? ""),
      });
      return;
    }
    try {
      respond(res, 200, await auth.refresh(raw, requestMeta(req)));
    } catch (err) {
      res.clearCookie(REFRESH_COOKIE, cookieBase()); // a dead cookie is useless; drop it
      throw err;
    }
  });

  router.post("/logout", requireXRequestedWith, async (req, res) => {
    await auth.logout(typeof req.cookies?.[REFRESH_COOKIE] === "string" ? req.cookies[REFRESH_COOKIE] : undefined);
    res.clearCookie(REFRESH_COOKIE, cookieBase());
    res.setHeader("Cache-Control", "no-store");
    res.status(204).end();
  });

  router.post("/change-password", authenticate(tokens), async (req, res) => {
    const body = parse(changePasswordSchema, req.body);
    respond(res, 200, await auth.changePassword(req.user!.id, body, requestMeta(req)));
  });

  return router;
}

export function meRouter({ auth, tokens }: Pick<Deps, "auth" | "tokens">): Router {
  const router = Router();
  router.get("/", authenticate(tokens), async (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    res.json(await auth.getProfile(req.user!.id));
  });
  return router;
}
