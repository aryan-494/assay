"use client";

import { useEffect, useRef } from "react";
import { answerParts, type Turn } from "@/lib/chat-contract";

export interface SourceSelection { messageId: string; ordinal: number }
export type OpenSource = (selection: SourceSelection, trigger: HTMLButtonElement) => void;
export const SOURCE_PANEL_ID = "conversation-sources";

/** Render only canonical, verified markers. Unmatched text remains text;
 * neither answers nor snippets are treated as HTML or URLs. */
export function CitedAnswer({ turn, selected, open }: {
  turn: Turn; selected: SourceSelection | null; open: OpenSource;
}) {
  const selectedOrdinal = selected?.messageId === turn.userMessageId ? selected.ordinal : null;
  const sources = [...turn.citations].sort((a,b) => a.ordinal - b.ordinal);
  return <>
    <p className="chat-answer-text">{answerParts(turn.answer, sources).map((part, index) => {
      if (part.kind === "text") return <span key={index}>{part.text}</span>;
      const citation = sources.find(c => c.ordinal === part.ordinal)!;
      return <button key={index} type="button" className="citation-chip"
        aria-label={"Source " + citation.ordinal + ": " + citation.filename}
        aria-controls={selected ? SOURCE_PANEL_ID : undefined} aria-expanded={selectedOrdinal === citation.ordinal}
        onClick={event => open({ messageId: turn.userMessageId, ordinal: citation.ordinal }, event.currentTarget)}>
        {citation.ordinal}
      </button>;
    })}</p>
    {!!sources.length && <div className="chat-source-footer">
      <button type="button" className="source-count" aria-expanded={selectedOrdinal !== null}
        aria-controls={selected ? SOURCE_PANEL_ID : undefined}
        onClick={event => open({ messageId: turn.userMessageId, ordinal: sources[0]!.ordinal }, event.currentTarget)}>
        {sources.length} {sources.length === 1 ? "source" : "sources"} <span aria-hidden="true">↗</span>
      </button>
    </div>}
  </>;
}

/** Non-modal on both desktop and mobile, leaving composer and history
 * accessible. Source snapshots remain useful after a document is deleted. */
export function CitationPanel({ turn, ordinal, close }: { turn: Turn; ordinal: number; close: () => void }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const selectedCard = useRef<HTMLLIElement>(null);
  useEffect(() => {
    heading.current?.focus({ preventScroll: true });
    selectedCard.current?.scrollIntoView({ block: "nearest" });
  }, [turn.userMessageId, ordinal]);
  return <aside id={SOURCE_PANEL_ID} className="citation-panel" aria-labelledby="citation-panel-title"
    onKeyDown={event => { if (event.key === "Escape") { event.stopPropagation(); close(); } }}>
    <header className="citation-panel-header">
      <div><h2 id="citation-panel-title" tabIndex={-1} ref={heading}>Sources</h2>
        <small>{turn.citations.length} {turn.citations.length === 1 ? "citation" : "citations"} · Saved evidence</small></div>
      <button type="button" className="button ghost citation-close" aria-label="Close sources" onClick={close}>×</button>
    </header>
    <div className="citation-panel-body">
      <ol className="source-list">
        {[...turn.citations].sort((a,b) => a.ordinal - b.ordinal).map(c => <li key={c.ordinal}
          ref={c.ordinal === ordinal ? selectedCard : undefined} className={"source-card" + (c.ordinal === ordinal ? " selected" : "")}
          aria-current={c.ordinal === ordinal ? "true" : undefined}>
          <div className="source-card-heading"><span className="source-number">{c.ordinal}</span>
            <div><strong>{c.filename}</strong>{c.page !== null && <small> · Page {c.page}</small>}</div>
          </div>
          <blockquote>{c.snippet || "No excerpt available."}</blockquote>
          {c.documentId === null && <small className="source-unavailable">Document unavailable · saved excerpt</small>}
        </li>)}
      </ol>
    </div>
  </aside>;
}
