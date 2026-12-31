"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useSession } from "@/components/auth/session-provider";
import { ApiError } from "@/lib/api-client";
import type { Turn, Step } from "@/lib/chat-contract";
import {
  ChatTurnController, EMPTY_CHAT, isActiveTurn, MAX_QUESTION_CHARS, normalizeQuestion, threadItems,
  type ChatSnapshot, type ThreadItem,
} from "@/lib/chat-turn-controller";
import { queryKeys } from "@/lib/query-keys";
import { uiError } from "@/lib/ui-errors";
import { useWorkspace } from "./workspace-context";
import { CitedAnswer, CitationPanel, type SourceSelection, type OpenSource } from "./citation-panel";

const EMPTY_TURNS: Turn[] = [];
const STEP_LABELS: Record<Step["node"], string> = {
  classify: "Classify question", rewrite: "Plan retrieval", retrieve: "Search workspace",
  grade: "Assess relevance", evidence: "Validate evidence", generate: "Draft answer",
  verify: "Verify grounding", finalize: "Save result",
};

function Steps({ steps, running }: { steps: readonly Step[]; running: boolean }) {
  if (!steps.length) return null;
  return <details className="chat-steps" open={running || undefined}>
    <summary>{steps.length} execution {steps.length === 1 ? "step" : "steps"}</summary>
    <ol>{steps.map((step, index) => <li key={index}>
      <span className={"step-dot" + (step.durationMs === null ? " active" : "")} aria-hidden="true" />
      <span>{STEP_LABELS[step.node]}</span>
      <small>{step.durationMs === null ? running ? "Running" : "Status unknown" : step.durationMs + " ms"}</small>
    </li>)}</ol>
  </details>;
}

function TurnCard({ item, snapshot, canAsk, cancel, selected, openSource }: {
  item: ThreadItem; snapshot: ChatSnapshot; canAsk: boolean; cancel: (id: string) => void;
  selected: SourceSelection | null; openSource: OpenSource;
}) {
  const { turn, attempt, id } = item;
  const terminal = !!turn && !isActiveTurn(turn);
  const running = !terminal && (attempt?.phase === "sending" || !!turn && isActiveTurn(turn));
  const stop = snapshot.stop?.mid === id ? snapshot.stop : null;
  const canStop = canAsk && running && (!!turn && isActiveTurn(turn) ||
    attempt?.phase === "sending" && !!attempt.progress?.messageId);
  const final = turn?.final;
  return <article className="chat-turn" aria-label="Conversation turn">
    <div className="chat-user"><span className="chat-bubble-label">You</span>
      <p className="chat-question">{turn?.question ?? attempt?.request.content}</p></div>
    <div className="chat-assistant">
      <div className="chat-assistant-heading">
        <span className="chat-assistant-mark" aria-hidden="true">A</span><strong>Assay</strong>
        {final?.grounded === true && <span className="status-pill positive">Grounded</span>}
        {turn?.status === "refused" && <span className="status-pill warning">Refused</span>}
        {turn?.status === "failed" && <span className="status-pill danger">Failed</span>}
        {running && <span className="status-pill">In progress</span>}
        {canStop && <button className="button secondary small-button stop-button" type="button"
          disabled={!!stop && stop.phase !== "error"} onClick={() => cancel(id)}>Stop</button>}
      </div>
      {attempt?.progress && <Steps steps={attempt.progress.steps} running={running && attempt.phase === "sending"} />}
      {terminal && turn?.final ? <>
        <CitedAnswer turn={turn} selected={selected} open={openSource} />
        <div className="chat-answer-meta">
          {final!.truncated && <span className="status-pill warning">Truncated answer</span>}
          <span>{(final!.latencyMs / 1000).toFixed(2)} s</span>
          <span>{final!.priceKnown ? "$" + final!.costUsd.toLocaleString("en-US", { maximumSignificantDigits: 4 }) : "Price unavailable"}</span>
          {final!.regenerations > 0 && <span>{final!.regenerations} {final!.regenerations === 1 ? "regeneration" : "regenerations"}</span>}
        </div>
      </> : terminal && turn ? <p className="muted">{uiError(new ApiError(422, turn.errorCode ?? "internal_error"),
        "The answer did not complete. No unverified text was saved.")}</p>
        : <p className="chat-progress-text" role="status">{running
          ? attempt?.phase === "sending" ? "Working on your answer. Only a verified, saved answer is shown." : "This answer is still in progress on the server."
          : "The answer status has not been confirmed."}</p>}
      {stop && !terminal && <p className="muted" role="status">{stop.notice}</p>}
    </div>
  </article>;
}

export function ConversationHistory({ cid }: { cid: string }) {
  const { api, user } = useSession(), ws = useWorkspace();
  const account = user!.id, cache = useQueryClient();
  const canAsk = ws.role !== "viewer";
  const controller = useRef<ChatTurnController | null>(null);
  const [snapshot, setSnapshot] = useState<ChatSnapshot>(EMPTY_CHAT);
  const [draft, setDraft] = useState(""), [topK, setTopK] = useState(5);
  const [selection, setSelection] = useState<SourceSelection | null>(null);
  const citationTrigger = useRef<HTMLButtonElement | null>(null);
  const [inputError, setInputError] = useState<string | null>(null);
  const scroll = useRef<HTMLDivElement>(null), nearBottom = useRef(true);
  const turnsKey = queryKeys.turns(account, ws.id, cid);
  const detail = useQuery({ queryKey: queryKeys.conversation(account, ws.id, cid), queryFn: ({ signal }) => api.conversation(ws.id, cid, signal) });
  const turns = useQuery({
    queryKey: turnsKey, queryFn: ({ signal }) => api.turns(ws.id, cid, signal),
    enabled: detail.isSuccess,
    refetchOnMount: "always",
    refetchInterval: query => (query.state.data?.some(isActiveTurn) || snapshot.attempt?.phase === "waiting") ? 1500 : false,
  });
  const history = turns.data ?? EMPTY_TURNS, attempt = snapshot.attempt;

  useEffect(() => {
    const instance = new ChatTurnController(api, ws.id, cid, setSnapshot, () => {
      void cache.invalidateQueries({ queryKey: queryKeys.turns(account, ws.id, cid) });
      void cache.invalidateQueries({ queryKey: queryKeys.conversations(account, ws.id) });
      void cache.invalidateQueries({ queryKey: queryKeys.conversation(account, ws.id, cid) });
    });
    controller.current = instance;
    setSnapshot(EMPTY_CHAT);
    return () => { controller.current = null; instance.dispose(); };
  }, [api, cache, account, ws.id, cid]);
  useEffect(() => { controller.current?.observeHistory(history); }, [history]);
  const items = threadItems(history, attempt);
  const accessLost = [detail.error, turns.error].some(error => error instanceof ApiError &&
    [401,403,404].includes(error.status));
  const selectedTurn = detail.isSuccess && !accessLost && selection
    ? items.find(item => item.id === selection.messageId)?.turn : null;
  const sourceTurn = selectedTurn?.citations.some(c => c.ordinal === selection?.ordinal) ? selectedTurn : null;
  const openSource: OpenSource = (next, trigger) => {
    citationTrigger.current = trigger;
    setSelection(next);
  };
  const closeSources = () => {
    setSelection(null);
    if (citationTrigger.current?.isConnected) citationTrigger.current.focus({ preventScroll: true });
    citationTrigger.current = null;
  };
  const active = history.some(isActiveTurn) || !!attempt && attempt.phase !== "settled";
  const awaitingHistory = attempt?.phase === "settled" && !history.some(t => t.userMessageId === attempt.request.id &&
    t.question === attempt.request.content && (!attempt.acceptedMessageId || t.messageId === attempt.acceptedMessageId) && !isActiveTurn(t));
  const blocked = accessLost || !canAsk || !detail.isSuccess || !turns.isSuccess || active || awaitingHistory ||
    snapshot.checking || snapshot.stop?.phase === "requesting";
  useEffect(() => {
    if (nearBottom.current && scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [history, snapshot]);

  function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (blocked) return;
    const content = normalizeQuestion(draft);
    if (!content) { setInputError("Enter a question using at most 8,000 characters without invalid control characters."); return; }
    if (!globalThis.crypto?.randomUUID) { setInputError("Use a secure browser context (HTTPS or localhost) to send a message."); return; }
    if (controller.current?.start({ id: crypto.randomUUID(), content, pipeline: { topK } })) {
      nearBottom.current = true;
      setDraft(""); setInputError(null);
    }
  }
  function enter(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (!blocked) event.currentTarget.form?.requestSubmit();
    }
  }
  function returnToDraft() {
    const original = controller.current?.returnToDraft();
    if (original) { setDraft(original.content); setTopK(original.pipeline?.topK ?? 5); }
  }
  const refresh = () => { void detail.refetch(); void turns.refetch(); };

  return <section className="chat-view" aria-label="Conversation">
    <header className="chat-header">
      <div className="chat-header-title"><Link href={"/" + ws.id + "/chat"}>← Conversations</Link>
        <h1>{!accessLost ? detail.data?.title ?? "Conversation" : "Conversation"}</h1></div>
      <button className="button secondary small-button" type="button" onClick={refresh} disabled={detail.isFetching || turns.isFetching}>Refresh</button>
    </header>
    <div className="chat-layout">
      <div className="chat-main">
        <div className="chat-scroll" ref={scroll} onScroll={event => {
          const e = event.currentTarget;
          nearBottom.current = e.scrollHeight - e.scrollTop - e.clientHeight < 120;
        }}>
          <div className="chat-thread">
            {detail.isPending || turns.isPending && detail.isSuccess ? <p role="status" className="muted">Loading conversation…</p> : null}
            {detail.isError || turns.isError ? <div className="notice" role="alert">
              {uiError(detail.isError ? detail.error : turns.error, "Unable to read the conversation.")}{" "}
              <button className="button secondary small-button" onClick={refresh}>Retry read</button></div> : null}
            {detail.isSuccess && turns.isSuccess && items.length === 0 && <div className="chat-empty">
              <span className="chat-empty-mark" aria-hidden="true">A</span>
              <h2>Ask your workspace</h2><p className="muted">Get answers grounded in the documents available to this workspace.</p>
            </div>}
            {detail.isSuccess && !accessLost && items.map(item => <TurnCard key={item.id} item={item} snapshot={snapshot} canAsk={canAsk}
              cancel={id => { void controller.current?.cancel(id); }} selected={sourceTurn ? selection : null} openSource={openSource} />)}
            {!accessLost && attempt && (attempt.phase === "uncertain" || attempt.phase === "waiting" || awaitingHistory) && <div className="panel chat-recovery">
              <h2>{attempt.phase === "uncertain" ? "Confirm the message status" : attempt.phase === "waiting" ? "Waiting for the saved answer" : "Syncing conversation history"}</h2>
              <p className="muted">{attempt.notice ?? (awaitingHistory ? "The terminal answer is available; refresh the saved history before sending another question." :
                "Check the original message. Reconnecting does not restart generation.")}</p>
              <div className="chat-recovery-actions">
                <button className="button secondary small-button" disabled={snapshot.checking} onClick={() => void controller.current?.checkStatus()}>
                  {snapshot.checking ? "Checking…" : "Check status"}</button>
                {canAsk && attempt.phase === "uncertain" && <button className="button small-button" disabled={snapshot.checking}
                  onClick={() => controller.current?.retry()}>Retry same message</button>}
              </div>
              {canAsk && attempt.notFound && <div className="chat-draft-recovery"><p className="muted">No matching turn could be read. Returning to the draft does not prove the request was never admitted or cancel it. A new send uses a new ID.</p>
                <button className="button secondary small-button" disabled={snapshot.checking} onClick={returnToDraft}>Return to draft</button></div>}
            </div>}
          </div>
        </div>
        <div className="chat-composer">
          {accessLost ? <p className="muted chat-readonly">Conversation unavailable.</p> : canAsk ? <form className="chat-composer-inner" onSubmit={send}>
            <label htmlFor="chat-question" className="chat-composer-label">Your question</label>
            <textarea className="input chat-input" id="chat-question" value={draft} rows={3} maxLength={MAX_QUESTION_CHARS * 2}
              placeholder="Ask a question about your workspace documents…" onChange={event => { setDraft(event.target.value); setInputError(null); }}
              onKeyDown={enter} aria-invalid={!!inputError} aria-describedby={inputError ? "chat-input-error" : undefined} />
            {inputError && <p className="field-error" role="alert" id="chat-input-error">{inputError}</p>}
            <div className="chat-composer-actions">
              <label className="chat-source-limit">Sources <select value={topK} onChange={e => setTopK(Number(e.target.value))}>
                {[3,5,10,20].map(k => <option key={k} value={k}>{k}</option>)}</select></label>
              <small className="chat-key-hint">Enter to send · Shift+Enter for a new line</small>
              <button className="button chat-send" disabled={blocked || !draft.trim()} type="submit">Send</button>
            </div>
          </form> : <p className="muted chat-readonly">You have read-only access to this workspace.</p>}
        </div>
      </div>
      {sourceTurn && selection && <CitationPanel turn={sourceTurn} ordinal={selection.ordinal} close={closeSources} />}
    </div>
  </section>;
}
