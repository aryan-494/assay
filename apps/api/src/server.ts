import { createApp } from "./app";
import { loadConfig } from "./config/env";
import { loadOptionalUploadConfig } from "./config/uploads";
import { closeDb } from "./db/client";
import { createLogger } from "./lib/logger";
import { createS3Storage } from "./lib/storage";
import { sweepTempObjects } from "./modules/documents/documents.sweeper";

let config: ReturnType<typeof loadConfig>;
let uploadConfig: ReturnType<typeof loadOptionalUploadConfig>;
try {
  config = loadConfig();
  uploadConfig = loadOptionalUploadConfig(); // null = uploads not configured
} catch (err) {
  // A readable message, no stack trace: the problem is the environment, not the code.
  console.error((err as Error).message);
  process.exit(1);
}
const logger = createLogger(config);
// Uploads are optional: only build the S3 client (and the routes that need it) when configured.
const storage = uploadConfig
  ? createS3Storage({
      endpoint: uploadConfig.S3_ENDPOINT,
      region: uploadConfig.S3_REGION,
      bucket: uploadConfig.S3_BUCKET,
      accessKeyId: uploadConfig.S3_ACCESS_KEY,
      secretAccessKey: uploadConfig.S3_SECRET_KEY,
      forcePathStyle: uploadConfig.S3_FORCE_PATH_STYLE,
    })
  : null;
if (storage && uploadConfig?.S3_CREATE_BUCKET) {
  await storage.ensureBucket().catch((err) => {
    logger.error({ err }, "could not reach or create the storage bucket");
    process.exit(1);
  });
}
const { app, auth } = createApp(config, logger, uploadConfig && storage ? { uploads: { config: uploadConfig, storage } } : {});
logger.info({ uploads: Boolean(storage) }, storage ? "uploads enabled" : "uploads not configured; document routes are off");

const server = app.listen(config.PORT, () => {
  logger.info({ port: config.PORT, env: config.NODE_ENV }, "api listening");
});

// Hourly housekeeping: drop long-expired refresh tokens.
const purge = setInterval(() => {
  auth.purgeExpired().then(
    (n) => n > 0 && logger.info({ deleted: n }, "purged expired refresh tokens"),
    (err) => logger.error({ err }, "purge failed"),
  );
}, 3_600_000);
purge.unref();

if (storage) {
  const sweep = setInterval(() => {
    sweepTempObjects(storage, logger).catch((err) => logger.error({ err }, "temp object sweep failed"));
  }, 3_600_000);
  sweep.unref();
}

let shuttingDown = false;
async function shutdown(signal: string) {
  if (shuttingDown) return;
  shuttingDown = true;
  logger.info({ signal }, "shutting down");
  const force = setTimeout(() => process.exit(1), 10_000); // never hang forever
  force.unref();
  server.close(async () => {
    await closeDb();
    process.exit(0);
  });
  server.closeIdleConnections();
}
process.on("SIGTERM", () => void shutdown("SIGTERM"));
process.on("SIGINT", () => void shutdown("SIGINT"));
process.on("unhandledRejection", (err) => logger.error({ err }, "unhandled rejection"));
