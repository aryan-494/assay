/** Every protected cache key starts with the authenticated identity.
 * A workspace switch or auth transition must never expose another user's data.
 */
export const queryKeys = {
  workspaces: (user: string) => ["account", user, "workspaces"] as const,
  conversations: (user: string, workspace: string) => ["account", user, "workspace", workspace, "conversations"] as const,
  conversation: (user: string, workspace: string, cid: string) => ["account", user, "workspace", workspace, "conversation", cid] as const,
  turns: (user: string, workspace: string, cid: string) => ["account", user, "workspace", workspace, "conversation", cid, "turns"] as const,
  evalDatasets: (user: string, workspace: string) => ["account", user, "workspace", workspace, "eval", "datasets"] as const,
  evalDataset: (user: string, workspace: string, dataset: string) => ["account", user, "workspace", workspace, "eval", "dataset", dataset] as const,
  evalCases: (user: string, workspace: string, dataset: string, status: string, type: string) =>
    ["account", user, "workspace", workspace, "eval", "dataset", dataset, "cases", status, type] as const,
  evalCase: (user: string, workspace: string, dataset: string, caseId: string) =>
    ["account", user, "workspace", workspace, "eval", "dataset", dataset, "case", caseId] as const,
};
