import pino, { type Logger } from "pino";
import type { Config } from "../config/env";

export function createLogger(config: Pick<Config, "LOG_LEVEL" | "NODE_ENV">): Logger {
  return pino({
    level: config.NODE_ENV === "test" ? "silent" : config.LOG_LEVEL,
    // Safety net: even if a handler logs a request object, secrets are masked.
    redact: {
      paths: [
        "req.headers.authorization",
        "req.headers.cookie",
        'res.headers["set-cookie"]',
        "*.password",
        "*.currentPassword",
        "*.newPassword",
        "*.refreshToken",
        "*.accessToken",
      ],
      censor: "[redacted]",
    },
    transport: config.NODE_ENV === "development" ? { target: "pino-pretty", options: { colorize: true } } : undefined,
  });
}
