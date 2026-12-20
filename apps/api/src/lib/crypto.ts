import { createHash, randomBytes } from "node:crypto";

/** SHA-256 digest as a Buffer (stored in bytea columns). */
export const sha256 = (value: string): Buffer => createHash("sha256").update(value).digest();

/** 256-bit random secret, URL-safe. Used for refresh tokens. Only its hash is stored. */
export const randomToken = (): string => randomBytes(32).toString("base64url");
