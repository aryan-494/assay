import { createHash } from "node:crypto";
import { SignJWT } from "jose";

export interface AiQueryRequest {
  question: string;
  conversation: { role: "user" | "assistant"; content: string }[];
  index_config_id: string;
  pipeline_config: { top_k: number };
}

export interface AiCallContext {
  workspaceId: string;
  userId: string;
  requestId: string;
}

const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function identity(value: string): string {
  if (typeof value !== "string" || value.length !== 36 || !uuid.test(value) ||
      value === "00000000-0000-0000-0000-000000000000") {
    throw new Error("Invalid internal identity");
  }
  return value.toLowerCase();
}

/** Only call after workspace membership and chat:ask authorization. */
export function createQuerySigner(config: {
  secret: string;
  accessSecret: string;
  issuer?: string;
  audience?: string;
}) {
  const { secret, accessSecret, issuer = "assay-api", audience = "assay-ai" } = config;
  if (!secret?.trim() || Buffer.byteLength(secret) < 32 || !accessSecret?.trim() ||
      secret === accessSecret || !issuer.trim() || !audience.trim()) {
    throw new Error("Invalid internal service credentials");
  }
  const key = new TextEncoder().encode(secret);

  return async (request: AiQueryRequest, context: AiCallContext) => {
    const topK = request.pipeline_config.top_k;
    if (!Number.isInteger(topK) || topK < 1 || topK > 20) throw new Error("Invalid top_k");
    // Construct the wire object explicitly. Extra caller properties never cross this boundary.
    const body = Buffer.from(JSON.stringify({
      question: request.question,
      conversation: request.conversation.map(({ role, content }) => ({ role, content })),
      index_config_id: identity(request.index_config_id),
      pipeline_config: { top_k: topK },
    }), "utf8");
    const now = Math.floor(Date.now() / 1000);
    const token = await new SignJWT({
      wid: identity(context.workspaceId),
      uid: identity(context.userId),
      rid: identity(context.requestId),
      bh: createHash("sha256").update(body).digest("hex"),
    })
      .setProtectedHeader({ alg: "HS256", typ: "JWT" })
      .setIssuer(issuer)
      .setAudience(audience)
      .setIssuedAt(now)
      .setExpirationTime(now + 60)
      .sign(key);
    // Send this buffer unchanged. Never reserialize after signing.
    return { body, token };
  };
}
