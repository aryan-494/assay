import "../loadEnv";
import { z } from "zod";

const boolish = z.enum(["true", "false"]).transform((v) => v === "true");

/**
 * Settings for object storage, uploads and the default index recipe.
 * Kept apart from config/env.ts so the Day 3 configuration is untouched. server.ts loads both at boot
 * and exits with a readable message if either is invalid.
 */
const schema = z
  .object({
    // Leave empty for real AWS S3. For MinIO use e.g. http://localhost:9000
    S3_ENDPOINT: z.url().optional(),
    S3_REGION: z.string().min(1).default("us-east-1"),
    S3_BUCKET: z.string().min(3).max(63),
    S3_ACCESS_KEY: z.string().min(1),
    S3_SECRET_KEY: z.string().min(1),
    // MinIO needs path-style URLs. Defaults to true when S3_ENDPOINT is set.
    S3_FORCE_PATH_STYLE: boolish.optional(),
    // Create the bucket at boot if it does not exist (handy for local MinIO).
    S3_CREATE_BUCKET: boolish.default(false),

    MAX_UPLOAD_MB: z.coerce.number().int().min(1).max(100).default(25),
    RATE_LIMIT_UPLOAD_PER_MIN: z.coerce.number().int().min(1).default(20),

    // Same names the Python services read, so one .env feeds both. No defaults: you choose the model.
    // The database only accepts 768-dimension embeddings (index_configs.embedding_dim = 768).
    EMBEDDING_PROVIDER: z.string().min(1),
    EMBEDDING_MODEL: z.string().min(1),
    DEFAULT_CHUNK_SIZE: z.coerce.number().int().min(64).max(4096).default(512),
    DEFAULT_CHUNK_OVERLAP: z.coerce.number().int().min(0).default(64),
  })
  .superRefine((v, ctx) => {
    if (v.DEFAULT_CHUNK_OVERLAP >= v.DEFAULT_CHUNK_SIZE) {
      ctx.addIssue({ code: "custom", path: ["DEFAULT_CHUNK_OVERLAP"], message: "must be smaller than DEFAULT_CHUNK_SIZE" });
    }
  })
  .transform((v) => ({
    ...v,
    S3_FORCE_PATH_STYLE: v.S3_FORCE_PATH_STYLE ?? v.S3_ENDPOINT !== undefined,
    maxUploadBytes: v.MAX_UPLOAD_MB * 1024 * 1024,
  }));

export type UploadConfig = z.infer<typeof schema>;

/** Every variable this module reads. If ANY of them is set, uploads are being asked for. */
export const UPLOAD_ENV_KEYS = [
  "S3_ENDPOINT", "S3_REGION", "S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY", "S3_FORCE_PATH_STYLE", "S3_CREATE_BUCKET",
  "MAX_UPLOAD_MB", "RATE_LIMIT_UPLOAD_PER_MIN",
  "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "DEFAULT_CHUNK_SIZE", "DEFAULT_CHUNK_OVERLAP",
] as const;

type Source = Record<string, string | undefined>;

/** Required to enable uploads. Everything else has a default or is optional. */
const REQUIRED_KEYS = ["S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY", "EMBEDDING_PROVIDER", "EMBEDDING_MODEL"] as const;

/** `KEY=` in a .env file means "not set": blank values are treated as absent. */
function present(source: Source): Source {
  const out: Source = {};
  for (const [k, v] of Object.entries(source)) if (v !== undefined && v.trim() !== "") out[k] = v;
  return out;
}

export function loadUploadConfig(source: Source = process.env): UploadConfig {
  const result = schema.safeParse(present(source));
  if (!result.success) {
    const lines = result.error.issues.map((i) => `  - ${i.path.join(".") || "(root)"}: ${i.message}`);
    throw new Error(`Invalid upload/storage configuration:\n${lines.join("\n")}`);
  }
  return result.data;
}

/**
 * Uploads are optional.
 *  - no upload variable set            -> null (API boots without upload routes or S3)
 *  - some set, a required one missing  -> throws, naming the missing variables (never values)
 *  - all required set                  -> validated config
 */
export function loadOptionalUploadConfig(source: Source = process.env): UploadConfig | null {
  const set = present(source);
  if (!UPLOAD_ENV_KEYS.some((k) => k in set)) return null;
  const missing = REQUIRED_KEYS.filter((k) => !(k in set));
  if (missing.length > 0) {
    throw new Error(
      "Incomplete upload/storage configuration. Set all of the upload variables, or remove them all to run without uploads.\n" +
        `  missing: ${missing.join(", ")}\n` +
        `  set:     ${UPLOAD_ENV_KEYS.filter((k) => k in set).join(", ")}`,
    );
  }
  return loadUploadConfig(set);
}
