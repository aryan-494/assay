import type { ErrorRequestHandler, RequestHandler } from "express";
import { AppError } from "../lib/errors";

const PROBLEM_BASE = "urn:assay:problem:";

/** Express 5 forwards rejected promises here, so route handlers need no try/catch. */
export const errorHandler: ErrorRequestHandler = (err, req, res, _next) => {
  const requestId = String(req.id ?? "");
  let status = 500;
  let code = "internal_error";
  let title = "Internal Server Error";
  let detail = "Something went wrong on our side.";
  let extra: Record<string, unknown> | undefined;

  if (err instanceof AppError) {
    ({ status, code, title } = err);
    detail = err.detail ?? err.title;
    extra = err.extra;
  } else if (err?.type === "entity.parse.failed") {
    status = 400; code = "invalid_json"; title = "Bad Request"; detail = "The request body is not valid JSON.";
  } else if (err?.type === "entity.too.large") {
    status = 413; code = "payload_too_large"; title = "Payload Too Large"; detail = "The request body is too large.";
  } else if (err?.type === "charset.unsupported" || err?.type === "encoding.unsupported") {
    status = 415; code = "unsupported_encoding"; title = "Unsupported Media Type"; detail = "Unsupported request encoding.";
  }

  if (status >= 500) {
    // Full detail goes to the log, never to the client.
    (req.log ?? console).error({ err, requestId }, "unhandled error");
  }

  if (status === 401) res.setHeader("WWW-Authenticate", 'Bearer realm="assay"');
  res
    .status(status)
    .type("application/problem+json")
    .json({ type: PROBLEM_BASE + code, title, status, detail, code, instance: req.path, requestId, ...extra });
};

export const notFoundHandler: RequestHandler = (req, res) => {
  res.status(404).type("application/problem+json").json({
    type: PROBLEM_BASE + "route_not_found",
    title: "Not Found",
    status: 404,
    detail: "No such route.",
    code: "route_not_found",
    instance: req.path,
    requestId: String(req.id ?? ""),
  });
};
