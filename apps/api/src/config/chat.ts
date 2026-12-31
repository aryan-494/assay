/** Chat is explicitly opt-in via AI_SERVICE_URL. An internal JWT secret alone
 * may have been configured for the Python service and must not expose routes.
 * Never include environment values in errors.
 */
type Source = Record<string, string | undefined>;

export interface ChatRouteConfig {
  userRatePerMinute: number;
  workspaceRatePerMinute: number;
  browserWriteTimeoutMs: number;
}
export interface ChatConfig extends ChatRouteConfig {
  serviceUrl: string;
  internalSecret: string;
  issuer: string;
  audience: string;
  connectTimeoutMs: number;
  idleTimeoutMs: number;
  totalTimeoutMs: number;
  capacity: number;
  perUser: number;
  perWorkspace: number;
  leaseMs: number;
  heartbeatMs: number;
  shutdownGraceMs: number;
}

function invalid(key: string): never {
  throw new Error("Invalid chat configuration: " + key);
}
function number(source: Source, key: string, fallback: number, min: number, max: number): number {
  const raw = source[key];
  if (raw === undefined || raw.trim() === "") return fallback;
  if (!/^[0-9]+$/.test(raw)) invalid(key);
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value < min || value > max) invalid(key);
  return value;
}
function label(source: Source, key: string, fallback: string): string {
  const raw = source[key];
  if (raw === undefined || raw.trim() === "") return fallback;
  if (!/^[A-Za-z0-9._:-]{1,128}$/.test(raw)) invalid(key);
  return raw;
}
function origin(raw: string): string {
  let url: URL;
  try { url = new URL(raw); } catch { return invalid("AI_SERVICE_URL"); }
  // Match the AI client's fixed endpoint resolution; no credentials, path,
  // query, fragment, redirects, caller-supplied host or external model URL.
  if (!/^https?:\/\/[^/?#@%\\\s\x00-\x1f\x7f]+\/?$/i.test(raw) ||
      (url.protocol !== "http:" && url.protocol !== "https:") ||
      url.username || url.password || url.pathname !== "/" || url.search || url.hash ||
      raw.includes("?") || raw.includes("#")) invalid("AI_SERVICE_URL");
  return url.origin;
}
export function loadOptionalChatConfig(accessSecret: string, source: Source = process.env): ChatConfig | null {
  const requested = source.AI_SERVICE_URL;
  if (requested === undefined || requested.trim() === "") return null;
  const serviceUrl = origin(requested);
  const internalSecret = source.INTERNAL_JWT_SECRET;
  if (!internalSecret || !internalSecret.trim() || Buffer.byteLength(internalSecret, "utf8") < 32 ||
      internalSecret === accessSecret) invalid("INTERNAL_JWT_SECRET (required, >=32 bytes, distinct from JWT_ACCESS_SECRET)");

  const result: ChatConfig = {
    serviceUrl, internalSecret,
    issuer: label(source, "INTERNAL_JWT_ISSUER", "assay-api"),
    audience: label(source, "INTERNAL_JWT_AUDIENCE", "assay-ai"),
    connectTimeoutMs: number(source, "AI_CONNECT_TIMEOUT_MS", 70_000, 100, 610_000),
    idleTimeoutMs: number(source, "AI_STREAM_IDLE_TIMEOUT_MS", 25_000, 100, 610_000),
    totalTimeoutMs: number(source, "AI_TOTAL_TIMEOUT_MS", 90_000, 100, 620_000),
    capacity: number(source, "CHAT_CAPACITY", 4, 1, 128),
    perUser: number(source, "CHAT_PER_USER", 1, 1, 128),
    perWorkspace: number(source, "CHAT_PER_WORKSPACE", 2, 1, 128),
    leaseMs: number(source, "CHAT_LEASE_MS", 120_000, 30_000, 3_600_000),
    heartbeatMs: number(source, "CHAT_HEARTBEAT_MS", 15_000, 1000, 1_200_000),
    browserWriteTimeoutMs: number(source, "CHAT_BROWSER_WRITE_TIMEOUT_MS", 3000, 100, 60_000),
    userRatePerMinute: number(source, "RATE_LIMIT_CHAT_PER_MIN", 15, 1, 10_000),
    workspaceRatePerMinute: number(source, "RATE_LIMIT_CHAT_WORKSPACE_PER_MIN", 60, 1, 100_000),
    shutdownGraceMs: number(source, "CHAT_SHUTDOWN_GRACE_MS", 5000, 0, 7000),
  };
  if (result.connectTimeoutMs > result.totalTimeoutMs || result.idleTimeoutMs > result.totalTimeoutMs)
    invalid("AI_TOTAL_TIMEOUT_MS");
  if (result.perUser > result.capacity || result.perWorkspace > result.capacity)
    invalid("CHAT_CAPACITY");
  if (result.heartbeatMs > result.leaseMs / 3)
    invalid("CHAT_HEARTBEAT_MS");
  return result;
}
