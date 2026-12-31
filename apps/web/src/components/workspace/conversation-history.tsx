"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useSession } from "@/components/auth/session-provider";
import { queryKeys } from "@/lib/query-keys";
import { uiError } from "@/lib/ui-errors";
import { useWorkspace } from "./workspace-context";

export function ConversationHistory({ cid }: { cid: string }) {
  const { api, user } = useSession(), ws = useWorkspace();
  const account = user!.id;
  const detail = useQuery({ queryKey: queryKeys.conversation(account, ws.id, cid), queryFn: ({ signal }) => api.conversation(ws.id, cid, signal) });
  const turns = useQuery({
    queryKey: queryKeys.turns(account, ws.id, cid), queryFn: ({ signal }) => api.turns(ws.id, cid, signal),
    enabled: detail.isSuccess,
    refetchInterval: query => query.state.data?.some(turn => turn.status === "pending" || turn.status === "streaming") ? 1500 : false,
  });
  return <section className="conversation-index">
    <Link href={"/" + ws.id + "/chat"}>← Conversations</Link>
    {detail.isPending ? <p role="status">Loading conversation…</p> : detail.isError
      ? <div className="panel empty-panel"><p role="alert">{uiError(detail.error)}</p><button className="button secondary" onClick={() => void detail.refetch()}>Retry</button></div>
      : <>
        <h1>{detail.data.title}</h1>
        {turns.isPending ? <p role="status">Loading messages…</p> : turns.isError
          ? <div className="panel empty-panel"><p role="alert">{uiError(turns.error)}</p><button className="button secondary" onClick={() => void turns.refetch()}>Retry</button></div>
          : turns.data.length === 0 ? <div className="panel empty-panel"><h2>No messages yet</h2></div>
          : <div className="history-stack">{turns.data.map(turn => <article key={turn.userMessageId} className="panel history-turn">
              <p className="history-question">{turn.question}</p>
              {turn.answer ? <p className="history-answer">{turn.answer}</p> : <p className="muted">{turn.status}</p>}
              {turn.citations.length > 0 && <ul className="history-citations">{turn.citations.map(c => <li key={c.ordinal}>
                <strong>[{c.ordinal}] {c.filename}</strong>{c.page !== null && <small> · Page {c.page}</small>}<p>{c.snippet}</p>
              </li>)}</ul>}
            </article>)}</div>}
      </>}
  </section>;
}
