import { notFound } from "next/navigation";
import type { ReactNode } from "react";
import { WorkspaceShell } from "@/components/workspace/workspace-shell";
import { uuid } from "@/lib/chat-contract";

export default async function WorkspaceLayout({ children, params }: { children: ReactNode; params: Promise<{ ws: string }> }) {
  const { ws } = await params;
  try { uuid(ws); } catch { notFound(); }
  return <WorkspaceShell workspaceId={ws}>{children}</WorkspaceShell>;
}
