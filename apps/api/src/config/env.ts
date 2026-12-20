import "../loadEnv";
import { z } from "zod";

const boolish = z.enum(["true", "false"]).transform((v) => v === "true");

const schema = z
  .object({
    NODE_ENV: z.enum(["development", "test", "production"]).default("development"),
    PORT: z.coerce.number().int().min(1).max(65535).default(4000),
    LOG_LEVEL: z.enum(["fatal", "error", "warn", "info", "debug", "trace", "silent"]).default("info"),

    DATABASE_URL: z.string().min(1, "DATABASE_URL is required (the app role, not the owner)"),

    JWT_ACCESS_SECRET: z.string().min(32, "JWT_ACCESS_SECRET must be at least 32 characters"),
    JWT_ACCESS_TTL: z.coerce.number().int().min(60).max(3600).default(900), // seconds
    REFRESH_TTL_DAYS: z.coerce.number().int().min(1).max(90).default(30),

    // Comma-separated explicit allow-list. "*" is refused because cookies are used.
    CORS_ORIGINS: z
      .string()
      .default("http://localhost:3000")
      .transform((s) => s.split(",").map((x) => x.trim()).filter(Boolean)),

    // Defaults to true in production, false elsewhere (plain http on localhost).
    COOKIE_SECURE: boolish.optional(),
    // Number of reverse proxies in front of the API (0 = none). Needed for correct client IPs.
    TRUST_PROXY_HOPS: z.coerce.number().int().min(0).max(5).default(0),

    // Argon2id cost. Defaults follow the OWASP minimum (19 MiB, 2 iterations, 1 lane).
    ARGON2_MEMORY_KIB: z.coerce.number().int().min(1024).max(1_048_576).default(19_456),
    ARGON2_TIME_COST: z.coerce.number().int().min(1).max(10).default(2),

    RATE_LIMIT_ENABLED: boolish.default(true),
    RATE_LIMIT_GLOBAL_PER_MIN: z.coerce.number().int().min(1).default(300),
    RATE_LIMIT_AUTH_PER_15MIN: z.coerce.number().int().min(1).default(30), // per IP, login + register
    RATE_LIMIT_LOGIN_PER_EMAIL_15MIN: z.coerce.number().int().min(1).default(10), // failed attempts per email
  })
  .superRefine((v, ctx) => {
    if (v.CORS_ORIGINS.includes("*")) {
      ctx.addIssue({ code: "custom", path: ["CORS_ORIGINS"], message: 'wildcard "*" is not allowed with cookies' });
    }
  })
  .transform((v) => ({ ...v, COOKIE_SECURE: v.COOKIE_SECURE ?? v.NODE_ENV === "production" }));

export type Config = z.infer<typeof schema>;
export type ConfigInput = z.input<typeof schema>;

/** Validates configuration and fails fast. Error output names variables, never their values. */
export function loadConfig(source: Record<string, string | undefined> = process.env): Config {
  const result = schema.safeParse(source);
  if (!result.success) {
    const lines = result.error.issues.map((i) => `  - ${i.path.join(".") || "(root)"}: ${i.message}`);
    throw new Error(`Invalid environment configuration:\n${lines.join("\n")}`);
  }
  return result.data;
}
