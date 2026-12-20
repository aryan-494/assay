import net from "node:net";
import type { Request } from "express";

export interface RequestMeta {
  ip: string | null;
  userAgent: string | null;
}

/** Client metadata stored with sessions and audit entries. `req.ip` is only trustworthy when TRUST_PROXY_HOPS is right. */
export function requestMeta(req: Request): RequestMeta {
  const ip = req.ip && net.isIP(req.ip) ? req.ip : null;
  const ua = req.get("user-agent");
  return { ip, userAgent: ua ? ua.slice(0, 255) : null };
}

/** DB timestamps come back as strings; the API always returns ISO 8601 UTC. */
export const iso = (value: string | Date): string => new Date(value).toISOString();
