import { Router, type Request, type RequestHandler } from "express";
import { rateLimit } from "express-rate-limit";
import { z } from "zod";
import type { AccessTokenService } from "../../lib/accessToken";
import { AppError, ConflictError } from "../../lib/errors";
import { parse } from "../../lib/validate";
import { authenticate } from "../../middleware/authenticate";
import { requirePermission } from "../../middleware/rbac";
import { tenantContext } from "../../middleware/tenantContext";
import type { WorkspaceService } from "../workspaces/workspaces.service";
import { BrowserChannel } from "./chat.channel";
import * as repo from "./chat.repo";
import type { ChatRuntime } from "./chat.runtime";
import { conversationListQuery, conversationParams, createConversationBody, messageParams, sendMessageBody, turnListQuery } from "./chat.schemas";

interface Deps extends ChatRuntime {
  workspaces: WorkspaceService;
  tokens: AccessTokenService;
  rateLimitEnabled: boolean;
}
const empty = z.strictObject({});
const actorOf = (req: Request): repo.ChatActor => ({ workspaceId: req.tenant!.workspaceId, userId: req.user!.id });
const cidOf = (req: Request) => parse(conversationParams, { cid: req.params.cid }).cid;
const midOf = (req: Request) => parse(messageParams, { cid: req.params.cid, mid: req.params.mid });

// Express's mergeParams also includes :ws, which tenantContext already
// resolves. Validate only the explicit route-local path fields.
function json(req: Request, required = false) {
  const hasBody = req.headers["transfer-encoding"] !== undefined ||
    (req.headers["content-length"] !== undefined && req.headers["content-length"] !== "0");
  if ((required || hasBody) && !req.is("application/json")) {
    throw new AppError(415, "unsupported_media_type", "Unsupported Media Type", "Use application/json.");
  }
}
async function safe<T>(operation: () => Promise<T>): Promise<T> {
  try { return await operation(); }
  catch (err) {
    if (err instanceof AppError) throw err;
    // Drizzle errors can carry SQL parameter values, including private text.
    throw new AppError(500, "persistence_failed", "Internal Server Error", "The chat operation could not be completed.");
  }
}

function limiter(enabled: boolean, max: number, scope: "user" | "workspace"): RequestHandler {
  if (!enabled) return (_req, _res, next) => next();
  return rateLimit({
    windowMs: 60_000,
    limit: max,
    standardHeaders: "draft-7",
    legacyHeaders: false,
    keyGenerator: req => scope === "user" ? "chat:u:" + req.user!.id : "chat:w:" + req.tenant!.workspaceId,
    validate: { keyGeneratorIpFallback: false },
    handler: (_req, res) => {
      res.status(429).type("application/problem+json").json({
        type: "urn:assay:problem:rate_limited", title: "Too Many Requests", status: 429,
        detail: "Too many chat messages. Try again shortly.", code: "rate_limited",
      });
    },
  });
}

/** /v1/workspaces/:ws/conversations — never sign requests before auth/RBAC. */
export function chatRouter(d: Deps): Router {
  const router = Router({ mergeParams: true });
  router.use(authenticate(d.tokens), tenantContext(d.workspaces));
  router.use((_req, res, next) => { res.setHeader("Cache-Control", "no-store"); next(); });
  const userLimit = limiter(d.rateLimitEnabled, d.config.userRatePerMinute, "user");
  const workspaceLimit = limiter(d.rateLimitEnabled, d.config.workspaceRatePerMinute, "workspace");

  router.post("/", requirePermission("chat:ask"), async (req, res) => {
    parse(empty, req.query);
    json(req);
    const { title } = parse(createConversationBody, req.body);
    res.status(201).json(await safe(() => repo.createConversation(actorOf(req), title)));
  });
  router.get("/", requirePermission("workspace:read"), async (req, res) => {
    const { limit } = parse(conversationListQuery, req.query);
    res.json({ items: await safe(() => repo.listConversations(actorOf(req), limit)) });
  });
  router.get("/:cid", requirePermission("workspace:read"), async (req, res) => {
    parse(empty, req.query);
    const cid = cidOf(req);
    res.json(await safe(() => repo.getConversation(actorOf(req), cid)));
  });
  router.get("/:cid/messages", requirePermission("workspace:read"), async (req, res) => {
    const cid = cidOf(req);
    const { limit } = parse(turnListQuery, req.query);
    res.json({ items: await safe(() => repo.listTurns(actorOf(req), cid, limit)) });
  });
  // mid denotes the client-generated user message UUID, not the assistant UUID.
  router.get("/:cid/messages/:mid", requirePermission("workspace:read"), async (req, res) => {
    parse(empty, req.query);
    const { cid, mid } = midOf(req);
    res.json(await safe(() => repo.getTurn(actorOf(req), cid, mid)));
  });
  router.post("/:cid/messages", requirePermission("chat:ask"), userLimit, workspaceLimit, async (req, res) => {
    parse(empty, req.query);
    const cid = cidOf(req);
    json(req, true);
    const input = parse(sendMessageBody, req.body);
    const channel = new BrowserChannel(res, d.config.browserWriteTimeoutMs);
    try {
      // No req.close cancellation listener. A vanished subscriber must not
      // prevent finalization of the already-admitted durable turn.
      await d.service.submit(actorOf(req), cid, input, channel);
    } catch (err) {
      if (res.headersSent || res.destroyed) {
        channel.end(); // never attempt a second HTTP response
        return;
      }
      if (err instanceof AppError) throw err;
      throw new AppError(500, "internal_error", "Internal Server Error", "The answer could not be started.");
    }
  });
  router.post("/:cid/messages/:mid/cancel", requirePermission("chat:ask"), async (req, res) => {
    parse(empty, req.query);
    json(req);
    parse(empty, req.body);
    const { cid, mid } = midOf(req);
    const result = await safe(() => d.service.cancel(actorOf(req), cid, mid));
    if (result.status === "not_local") throw new ConflictError("stream_not_local", "This answer is not running on this API process.");
    if (result.status === "finishing") throw new ConflictError("turn_finishing", "This answer is already being finalized.");
    res.status(result.status === "requested" ? 202 : 200).json(result);
  });

  return router;
}
