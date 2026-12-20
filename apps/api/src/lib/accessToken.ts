import { errors, jwtVerify, SignJWT } from "jose";
import { UnauthorizedError } from "./errors";
import { isUuid } from "../db/withTenant";

const ISSUER = "assay-api";
const AUDIENCE = "assay-web";

export interface AccessTokenService {
  sign(userId: string): Promise<{ token: string; expiresIn: number }>;
  /** Returns the user id. Throws UnauthorizedError (code token_expired or invalid_token). */
  verify(token: string): Promise<{ userId: string }>;
}

/**
 * Short-lived access JWT (HS256). It carries only the user id. It deliberately does NOT carry a
 * workspace or role: those are looked up per request, so removing a member takes effect at once.
 */
export function createAccessTokenService(opts: { secret: string; ttlSeconds: number }): AccessTokenService {
  const key = new TextEncoder().encode(opts.secret);
  return {
    async sign(userId) {
      const token = await new SignJWT({})
        .setProtectedHeader({ alg: "HS256", typ: "JWT" })
        .setSubject(userId)
        .setIssuer(ISSUER)
        .setAudience(AUDIENCE)
        .setIssuedAt()
        .setExpirationTime(`${opts.ttlSeconds}s`)
        .sign(key);
      return { token, expiresIn: opts.ttlSeconds };
    },
    async verify(token) {
      try {
        const { payload } = await jwtVerify(token, key, {
          issuer: ISSUER,
          audience: AUDIENCE,
          algorithms: ["HS256"], // pins the algorithm: blocks "alg: none" and key-confusion tricks
        });
        if (typeof payload.sub !== "string" || !isUuid(payload.sub)) throw new Error("bad subject");
        return { userId: payload.sub };
      } catch (err) {
        if (err instanceof errors.JWTExpired) throw new UnauthorizedError("token_expired", "The access token has expired.");
        throw new UnauthorizedError("invalid_token", "The access token is invalid.");
      }
    },
  };
}
