import type { Logger } from "pino";
import type { ChatConfig, ChatRouteConfig } from "../../config/chat";
import { createAiClient } from "../../integrations/aiClient";
import { probeAiHealth } from "../../integrations/aiHealth";
import { createQuerySigner } from "../../integrations/internalQuery";
import * as repo from "./chat.repo";
import { ChatRegistry } from "./chat.registry";
import { ChatService } from "./chat.service";

export interface ChatRuntime {
  service: ChatService;
  config: ChatRouteConfig;
  ready(): Promise<boolean>;
}

/** Construct once per API process. Secrets remain inside the private signer. */
export function createChatRuntime(config: ChatConfig, accessSecret: string, logger: Logger): ChatRuntime {
  const sign = createQuerySigner({
    secret: config.internalSecret, accessSecret, issuer: config.issuer, audience: config.audience,
  });
  const client = createAiClient({
    serviceUrl: config.serviceUrl, sign,
    connectTimeoutMs: config.connectTimeoutMs,
    idleTimeoutMs: config.idleTimeoutMs,
    totalTimeoutMs: config.totalTimeoutMs,
  });
  const registry = new ChatRegistry({ total: config.capacity, perUser: config.perUser, perWorkspace: config.perWorkspace });
  const service = new ChatService(repo, client, registry, {
    leaseMs: config.leaseMs, heartbeatMs: config.heartbeatMs,
    onFailure(code, stage) { logger.warn({ code, stage }, "chat turn failure"); },
  });
  return {
    service,
    config: {
      userRatePerMinute: config.userRatePerMinute,
      workspaceRatePerMinute: config.workspaceRatePerMinute,
      browserWriteTimeoutMs: config.browserWriteTimeoutMs,
    },
    ready: () => probeAiHealth(config.serviceUrl),
  };
}
