import { createHash } from "node:crypto";
import { and, eq } from "drizzle-orm";
import type { Tx } from "../../db/client";
import { indexConfigs } from "../../db/schema";
import type { UploadConfig } from "../../config/uploads";

/** Fingerprint of everything that changes how a document is chunked and embedded. Same recipe, same hash. */
export function configHash(c: {
  chunkStrategy: string;
  chunkSize: number;
  chunkOverlap: number;
  embeddingProvider: string;
  embeddingModel: string;
  embeddingDim: number;
}): Buffer {
  return createHash("sha256")
    .update(JSON.stringify([c.chunkStrategy, c.chunkSize, c.chunkOverlap, c.embeddingProvider, c.embeddingModel, c.embeddingDim]))
    .digest();
}

/**
 * Returns the workspace's default index recipe, creating it on first use. Must run inside withTenant (index_configs is under RLS).
 * Safe under concurrency: ON CONFLICT DO NOTHING covers both unique rules (one default per workspace, one row per recipe hash).
 */
export async function ensureDefaultIndexConfig(tx: Tx, workspaceId: string, defaults: UploadConfig) {
  const recipe = {
    chunkStrategy: "recursive",
    chunkSize: defaults.DEFAULT_CHUNK_SIZE,
    chunkOverlap: defaults.DEFAULT_CHUNK_OVERLAP,
    embeddingProvider: defaults.EMBEDDING_PROVIDER,
    embeddingModel: defaults.EMBEDDING_MODEL,
    embeddingDim: 768,
  };
  const find = async () =>
    (await tx.select().from(indexConfigs).where(and(eq(indexConfigs.workspaceId, workspaceId), eq(indexConfigs.isDefault, true))).limit(1))[0];

  const existing = await find();
  if (existing) return existing;

  await tx
    .insert(indexConfigs)
    .values({ workspaceId, name: "default", ...recipe, configHash: configHash(recipe), isDefault: true })
    .onConflictDoNothing();
  const created = await find();
  if (!created) throw new Error("ensureDefaultIndexConfig: default index config missing after insert");
  return created;
}
