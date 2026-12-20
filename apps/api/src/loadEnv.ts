/**
 * Loads `.env` files into process.env before anything reads configuration.
 * Looks in apps/api/.env first, then the repo root .env. Variables that are already set
 * (for example by Docker, CI or your shell) are never overwritten.
 */
import { config } from "dotenv";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url)); // apps/api/src
for (const file of [path.resolve(here, "../.env"), path.resolve(here, "../../../.env")]) {
  config({ path: file, quiet: true });
}
