"use client";

import Link from "next/link";
import { useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import type { Workspace } from "@/lib/chat-contract";
import { Brand } from "@/components/auth/brand";
import { useSession } from "@/components/auth/session-provider";

export function AppHeader({ current, workspaces = [] }: { current?: Workspace; workspaces?: Workspace[] }) {
  const { user, logout } = useSession();
  const router = useRouter();
  const pathname = usePathname();
  const [leaving, setLeaving] = useState(false);
  async function signOut() {
    setLeaving(true);
    try { await logout(); router.replace("/login"); }
    finally { setLeaving(false); }
  }
  return (
    <header className="app-header">
      <div className="app-header-left">
        <Brand />
        {current && <>
          <span className="workspace-separator" aria-hidden="true">/</span>
          <select className="workspace-switch" aria-label="Select workspace" value={current.id}
            onChange={e => router.push("/" + e.target.value + "/chat")}>
            {workspaces.map(ws => <option key={ws.id} value={ws.id}>{ws.name}</option>)}
          </select>
        </>}
        {current && <nav className="app-nav" aria-label="Workspace sections">
          <Link href={"/" + current.id + "/chat"} aria-current={pathname.startsWith("/" + current.id + "/chat") ? "page" : undefined}>Chat</Link>
          <Link href={"/" + current.id + "/evaluation"} aria-current={pathname.startsWith("/" + current.id + "/evaluation") ? "page" : undefined}>Evaluation</Link>
        </nav>}
      </div>
      <div className="app-header-right">
        {current && <Link href="/workspaces" className="header-link">Workspaces</Link>}
        <span className="account-avatar" aria-hidden="true">{(user?.displayName.trim().charAt(0) || "A").toUpperCase()}</span>
        <span className="account-name" title={user?.email}>{user?.displayName}</span>
        <button className="button secondary sign-out" type="button" disabled={leaving} onClick={() => void signOut()}>{leaving ? "Signing out…" : "Sign out"}</button>
      </div>
    </header>
  );
}
