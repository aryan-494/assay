import { createApp } from "./app";
import { loadConfig } from "./config/env";
import { closeDb } from "./db/client";
import { createLogger } from "./lib/logger";

let config: ReturnType<typeof loadConfig>;
try {
  config = loadConfig();
} catch (err) {
  // A readable message, no stack trace: the problem is the environment, not the code.
  console.error((err as Error).message);
  process.exit(1);
}
const logger = createLogger(config);
const { app, auth } = createApp(config, logger);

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
