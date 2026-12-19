import { defineConfig } from "drizzle-kit";

// Used ONLY for `drizzle-kit pull` (introspect the migrated database into TypeScript types).
// Migrations themselves are plain SQL applied by src/db/migrate.ts.
export default defineConfig({
  dialect: "postgresql",
  out: "./src/db/.introspected",
  dbCredentials: { url: process.env.DATABASE_URL_OWNER! },
});
