"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { usePathname, useRouter } from "next/navigation";
import Link from "next/link";
import { useSession } from "@/components/auth/session-provider";
import { queryKeys } from "@/lib/query-keys";
import type { Conversation } from "@/lib/chat-contract";
import { uiError } from "@/lib/ui-errors";
import { useWorkspace } from "./workspace-context";

export function useConversations() {
  const { api, user } = useSession(), ws = useWorkspace();
  const account = user!.id;
  const key = queryKeys.conversations(account, ws.id);
  return useQuery({ queryKey: key, queryFn: ({ signal }) => api.conversations(ws.id, signal) });
}
export function useNewConversation() {
  const { api, user } = useSession(), ws = useWorkspace();
  const account = user!.id, router = useRouter(), client = useQueryClient();
  const key = queryKeys.conversations(account, ws.id);
  return useMutation({
    mutationFn: () => api.createConversation(ws.id),
    onSuccess: conversation => {
      if (api.user?.id !== account) return;
      client.setQueryData<Conversation[]>(key, previous => [conversation, ...(previous ?? []).filter(c => c.id !== conversation.id)].slice(0, 50));
      void client.invalidateQueries({ queryKey: key });
      router.push("/" + ws.id + "/chat/" + conversation.id);
    },
  });
}
function dateLabel(value: string) {
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(new Date(value));
}

export function ConversationSidebar() {
  const ws = useWorkspace(), pathname = usePathname();
  const query = useConversations(), create = useNewConversation(), base = "/" + ws.id + "/chat";
  return (
    <aside className="conversation-sidebar" aria-label="Conversation history">
      <div className="sidebar-top">
        <h2>Conversations</h2>
        {ws.role !== "viewer" && <button className="button" disabled={create.isPending} onClick={() => create.mutate()} type="button">
          {create.isPending ? "Creating…" : "+ New conversation"}
        </button>}
        {create.isError && <p className="notice" role="alert">{uiError(create.error)}</p>}
      </div>
      <nav className="conversation-nav" aria-label="Conversations">
        <Link href={base} className="conversation-link all-conversations" aria-current={pathname === base ? "page" : undefined}>All conversations</Link>
        {query.isPending ? <p className="muted sidebar-message" role="status">Loading…</p>
          : query.isError ? <p className="notice sidebar-message" role="alert">{uiError(query.error)} <button className="button ghost" onClick={() => void query.refetch()}>Retry</button></p>
          : query.data.map(c => <Link key={c.id} href={base + "/" + c.id} title={c.title}
            className="conversation-link" aria-current={pathname === base + "/" + c.id ? "page" : undefined}>
            <span className="conversation-link-title">{c.title}</span><small>{dateLabel(c.updatedAt)}</small>
          </Link>)}
      </nav>
      <div className="sidebar-bottom"><span className="status-pill">{ws.role}</span><span className="muted">Workspace access</span></div>
    </aside>
  );
}

export function ConversationIndex() {
  const ws = useWorkspace(), query = useConversations(), create = useNewConversation();
  const editable = ws.role !== "viewer";
  return (
    <section className="conversation-index">
      <div className="conversation-index-header">
        <div><h1>Conversations</h1><p className="muted">{ws.name}</p></div>
        {editable && <button className="button" disabled={create.isPending} type="button" onClick={() => create.mutate()}>
          {create.isPending ? "Creating…" : "+ New conversation"}
        </button>}
      </div>
      {create.isError && <p className="notice" role="alert">{uiError(create.error)}</p>}
      {query.isPending ? <div className="panel empty-panel" role="status">Loading conversations…</div>
      : query.isError ? <div className="panel empty-panel"><p role="alert">{uiError(query.error)}</p><button className="button secondary" onClick={() => void query.refetch()}>Try again</button></div>
      : query.data.length ? <div className="panel conversation-list">
        {query.data.map(c => <Link key={c.id} className="conversation-row" href={"/" + ws.id + "/chat/" + c.id}>
          <span><strong>{c.title}</strong><small>Updated {dateLabel(c.updatedAt)}</small></span><span aria-hidden="true">→</span>
        </Link>)}
      </div> : <div className="panel empty-panel">
        <h2>No conversations yet</h2><p className="muted">{editable ? "Start a conversation to ask questions about your indexed documents." : "Your viewer role allows read access only."}</p>
      </div>}
    </section>
  );
}
