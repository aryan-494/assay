import type { RequestHandler } from "express";
import { ForbiddenError } from "../lib/errors";

/**
 * CSRF guard for cookie-authenticated endpoints. A browser will not add a custom header to a
 * cross-site request unless CORS allows it, so requiring one proves the call came from our own web app.
 */
export const requireXRequestedWith: RequestHandler = (req, _res, next) => {
  if (!req.get("x-requested-with")) {
    throw new ForbiddenError("The X-Requested-With header is required on this endpoint.", "csrf_header_missing");
  }
  next();
};
