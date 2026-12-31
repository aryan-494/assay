"use client";

import { createContext, useContext, type ReactNode } from "react";
import type { Workspace } from "@/lib/chat-contract";

const Context = createContext<Workspace | null>(null);
export function WorkspaceProvider({ workspace, children }: { workspace: Workspace; children: ReactNode }) {
  return <Context.Provider value={workspace}>{children}</Context.Provider>;
}
export function useWorkspace() {
  const workspace = useContext(Context);
  if (!workspace) throw new Error("WorkspaceProvider is required.");
  return workspace;
}
