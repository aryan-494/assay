"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RequireSession } from "@/components/auth/session-gate";
import { useSession } from "@/components/auth/session-provider";
import { queryKeys } from "@/lib/query-keys";
import type { Workspace } from "@/lib/chat-contract";
import { uiError } from "@/lib/ui-errors";
import { AppHeader } from "./app-header";

export function WorkspaceList() {
  return <RequireSession><WorkspaceListContent /></RequireSession>;
}

function WorkspaceListContent() {
  const { api, user } = useSession();
  const account = user!.id, router = useRouter(), client = useQueryClient();
  const key = queryKeys.workspaces(account);
  const query = useQuery({ queryKey: key, queryFn: ({ signal }) => api.workspaces(signal) });
  const [name, setName] = useState("");
  const [showCreate, setShowCreate] = useState(false);
  const mutation = useMutation({
    mutationFn: (value: string) => api.createWorkspace(value),
    onSuccess: ws => {
      if (api.user?.id !== account) return;
      client.setQueryData<Workspace[]>(key, previous => [ws, ...(previous ?? []).filter(w => w.id !== ws.id)]);
      void client.invalidateQueries({ queryKey: key });
      router.push("/" + ws.id + "/chat");
    },
  });
  function submit(event: FormEvent) {
    event.preventDefault();
    const value = name.trim();
    if (value.length >= 2 && value.length <= 80 && !mutation.isPending) mutation.mutate(value);
  }

  return (
    <>
      <AppHeader />
      <main className="workspace-landing">
        <div className="workspace-landing-header">
          <div><h1>Workspaces</h1><p className="muted">Choose a workspace to continue.</p></div>
          <button type="button" className="button" aria-expanded={showCreate || query.data?.length === 0}
            onClick={() => { mutation.reset(); setShowCreate(value => !value); }}>+ New workspace</button>
        </div>
        {(showCreate || query.data?.length === 0) && <form className="panel create-workspace" onSubmit={submit}>
          <div className="field">
            <label htmlFor="workspace-name">Workspace name</label>
            <input className="input" id="workspace-name" value={name} onChange={event => setName(event.target.value)}
              placeholder="e.g. Product knowledge" required minLength={2} maxLength={80} disabled={mutation.isPending} />
          </div>
          <button className="button" type="submit" disabled={name.trim().length < 2 || mutation.isPending}>{mutation.isPending ? "Creating…" : "Create workspace"}</button>
          {mutation.isError && <p className="notice" role="alert">{uiError(mutation.error, "Could not create the workspace.")}</p>}
        </form>}
        {query.isPending ? <div className="panel empty-panel" role="status">Loading workspaces…</div>
          : query.isError ? <div className="panel empty-panel"><p role="alert">{uiError(query.error, "Could not load your workspaces.")}</p><button className="button secondary" onClick={() => void query.refetch()}>Try again</button></div>
          : query.data.length > 0 ? <div className="workspace-grid">
            {query.data.map(ws => <Link className="panel workspace-card" key={ws.id} href={"/" + ws.id + "/chat"}>
              <span className="workspace-card-icon" aria-hidden="true">{ws.name.charAt(0).toUpperCase()}</span>
              <div className="workspace-card-copy"><h2>{ws.name}</h2><span className="muted">{ws.slug}</span></div>
              <span className="status-pill">{ws.role}</span><span className="workspace-open" aria-hidden="true">→</span>
            </Link>)}
          </div> : <div className="panel empty-panel"><h2>No workspaces yet</h2><p className="muted">Create a workspace to organize your documents and conversations.</p></div>}
      </main>
    </>
  );
}
