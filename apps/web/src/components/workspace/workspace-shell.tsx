"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { RequireSession } from "@/components/auth/session-gate";
import { useSession } from "@/components/auth/session-provider";
import { queryKeys } from "@/lib/query-keys";
import { uiError } from "@/lib/ui-errors";
import { AppHeader } from "./app-header";
import { WorkspaceProvider } from "./workspace-context";
import { ConversationSidebar } from "./conversations";

export function WorkspaceShell({ workspaceId, children }: { workspaceId: string; children: ReactNode }) {
  return <RequireSession><WorkspaceGuard workspaceId={workspaceId}>{children}</WorkspaceGuard></RequireSession>;
}
function WorkspaceGuard({ workspaceId, children }: { workspaceId: string; children: ReactNode }) {
  const { api, user } = useSession();
  const pathname = usePathname();
  const query = useQuery({ queryKey: queryKeys.workspaces(user!.id), queryFn: ({ signal }) => api.workspaces(signal) });
  if (query.isPending) return <><AppHeader /><main className="center-state" role="status">Loading workspace…</main></>;
  if (query.isError) return <><AppHeader /><main className="center-state"><p role="alert">{uiError(query.error)}</p><button className="button secondary" onClick={() => void query.refetch()}>Try again</button></main></>;
  const workspace = query.data.find(ws => ws.id === workspaceId);
  if (!workspace) return <><AppHeader /><main className="center-state"><h1>Workspace not available</h1><p className="muted">It may not exist or your membership may have changed.</p><Link className="button" href="/workspaces">Back to workspaces</Link></main></>;
  // Switching identities or workspaces remounts descendant local state.
  return <WorkspaceProvider key={user!.id + ":" + workspace.id} workspace={workspace}>
    <div className="app-shell">
      <AppHeader current={workspace} workspaces={query.data} />
      <div className="app-shell-body">
        {pathname.startsWith("/" + workspaceId + "/chat") && <ConversationSidebar />}
        <main className="app-content">{children}</main>
      </div>
    </div>
  </WorkspaceProvider>;
}
