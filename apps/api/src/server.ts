import { createApp } from "./app";
import { loadConfig } from "./config/env";
import { loadOptionalUploadConfig } from "./config/uploads";
import { loadOptionalChatConfig } from "./config/chat";
import { createChatRuntime } from "./modules/chat/chat.runtime";
import { closeDb } from "./db/client";
import { createLogger } from "./lib/logger";
import { createS3Storage } from "./lib/storage";
import { sweepTempObjects } from "./modules/documents/documents.sweeper";

let config: ReturnType<typeof loadConfig>;
let uploadConfig: ReturnType<typeof loadOptionalUploadConfig>;
let chatConfig: ReturnType<typeof loadOptionalChatConfig>;
try {
  config = loadConfig();
  uploadConfig = loadOptionalUploadConfig(); // null = uploads not configured
  chatConfig = loadOptionalChatConfig(config.JWT_ACCESS_SECRET);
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
const chat = chatConfig ? createChatRuntime(chatConfig, config.JWT_ACCESS_SECRET, logger) : undefined;
const { app, auth } = createApp(config, logger, {
  ...(uploadConfig && storage ? { uploads: { config: uploadConfig, storage } } : {}),
  ...(chat ? { chat } : {}),
});
logger.info({ chat: Boolean(chat) }, chat ? "chat enabled" : "chat not configured; conversation routes are off");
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

let sweep: ReturnType<typeof setInterval> | undefined;
if (storage) {
  sweep = setInterval(() => {
    sweepTempObjects(storage, logger).catch((err) => logger.error({ err }, "temp object sweep failed"));
  }, 3_600_000);
  sweep.unref();
}

let shuttingDown = false;
async function shutdown(signal: string) {
  if (shuttingDown) return;
  shuttingDown = true;
  logger.info({ signal }, "shutting down");
  // Detached browser streams are not tracked by server.close(). Stop
  // admission and wait for the registry independently before closing PG.
  clearInterval(purge);
  clearInterval(sweep);
  chat?.service.registry.stopAccepting();
  const force = setTimeout(() => process.exit(1), 10_000);
  try {
    const httpClosed = new Promise<void>((resolve, reject) => {
      server.close(err => err ? reject(err) : resolve());
    });
    server.closeIdleConnections();
    await Promise.all([httpClosed, chat?.service.registry.drain(chatConfig?.shutdownGraceMs ?? 0)]);
    await closeDb();
    clearTimeout(force);
    process.exit(0);
  } catch {
    clearTimeout(force);
    logger.error({ code: "shutdown_failed" }, "graceful shutdown failed");
    process.exit(1);
  }
}
process.on("SIGTERM", () => void shutdown("SIGTERM"));
process.on("SIGINT", () => void shutdown("SIGINT"));
process.on("unhandledRejection", (err) => logger.error({ err }, "unhandled rejection"));
