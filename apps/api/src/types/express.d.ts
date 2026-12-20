import type { Role } from "../modules/workspaces/permissions";

declare global {
  namespace Express {
    interface Request {
      /** Set by `authenticate`. */
      user?: { id: string };
      /** Set by `tenantContext` after membership has been verified. */
      tenant?: { workspaceId: string; slug: string; name: string; role: Role };
    }
  }
}
export {};
