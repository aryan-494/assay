import type { RequestHandler } from "express";
import { UnauthorizedError } from "../lib/errors";
import type { AccessTokenService } from "../lib/accessToken";

/** Verifies the Bearer access token. Trusts nothing but the signed `sub` claim. */
export const authenticate =
  (tokens: AccessTokenService): RequestHandler =>
  async (req, _res, next) => {
    const header = req.get("authorization") ?? "";
    const match = /^Bearer ([A-Za-z0-9\-._~+/]+=*)$/.exec(header);
    if (!match?.[1]) throw new UnauthorizedError("missing_token", "A Bearer access token is required.");
    const { userId } = await tokens.verify(match[1]);
    req.user = { id: userId };
    next();
  };
