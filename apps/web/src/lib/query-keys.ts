/** Every protected cache key starts with the authenticated identity.
 * A workspace switch or auth transition must never expose another user's data.
 */
export const queryKeys = {
  workspaces: (user: string) => ["account", user, "workspaces"] as const,
  conversations: (user: string, workspace: string) => ["account", user, "workspace", workspace, "conversations"] as const,
  conversation: (user: string, workspace: string, cid: string) => ["account", user, "workspace", workspace, "conversation", cid] as const,
  turns: (user: string, workspace: string, cid: string) => ["account", user, "workspace", workspace, "conversation", cid, "turns"] as const,
};
