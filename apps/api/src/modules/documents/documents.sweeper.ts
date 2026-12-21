import type { Logger } from "pino";
import type { ObjectStorage } from "../../lib/storage";
import { TEMP_PREFIX } from "./keys";

/**
 * Deletes temp upload objects left behind by a crash between "copy to the final key" and "delete the temp object".
 * Temp objects are never referenced by the database, so age alone decides. Runs hourly from server.ts.
 */
export async function sweepTempObjects(
  storage: ObjectStorage,
  logger: Logger,
  opts: { olderThanHours?: number; limit?: number } = {},
): Promise<number> {
  const cutoff = new Date(Date.now() - (opts.olderThanHours ?? 24) * 3_600_000);
  const keys = await storage.listOlderThan(TEMP_PREFIX, cutoff, opts.limit ?? 1000);
  for (const key of keys) await storage.remove(key);
  if (keys.length > 0) logger.info({ deleted: keys.length }, "swept stale temp upload objects");
  return keys.length;
}
