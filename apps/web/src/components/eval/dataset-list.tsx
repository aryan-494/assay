"use client";

import Link from "next/link";
import { uiError } from "@/lib/ui-errors";
import { useWorkspace } from "@/components/workspace/workspace-context";
import { dateTime, Meter } from "./ui";
import { useDatasets } from "./use-eval";

export function DatasetList() {
  const ws = useWorkspace();
  const query = useDatasets();
  const items = query.data?.pages.flatMap(p => p.items) ?? [];
  return (
    <section className="eval-page" aria-labelledby="eval-title">
      <div className="eval-header">
        <div><h1 id="eval-title">Evaluation datasets</h1><p className="muted">{ws.name}</p></div>
      </div>
      <p className="muted eval-lede">Generated questions are untrusted candidates until a person reviews them. Approved cases can be frozen into an immutable golden dataset.</p>
      {query.isPending ? <div className="panel empty-panel" role="status">Loading datasets…</div>
      : query.isError ? <div className="panel empty-panel"><p role="alert">{uiError(query.error)}</p><button className="button secondary" onClick={() => void query.refetch()}>Try again</button></div>
      : items.length === 0 ? <div className="panel empty-panel"><h2>No datasets yet</h2>
          <p className="muted">Candidate datasets are created by the test-set generation job. See docs/DAY15.md for the command that queues one.</p></div>
      : <ul className="eval-card-list">{items.map(d => {
          const share = d.counts.total ? (d.counts.approved + d.counts.rejected) / d.counts.total : 0;
          return <li key={d.id} className="panel eval-card">
            <div className="eval-card-title">
              <Link href={"/" + ws.id + "/evaluation/" + d.id} className="eval-card-link"><strong>{d.name}</strong></Link>
              {d.kind === "golden" ? <span className="status-pill eval-golden">Golden v{d.version} · frozen</span>
                : d.frozenAt ? <span className="status-pill">Frozen</span> : <span className="status-pill">Candidates</span>}
            </div>
            <p className="muted eval-card-sub">Created {dateTime(d.createdAt)}{d.frozenAt ? " · frozen " + dateTime(d.frozenAt) : ""}</p>
            <dl className="eval-counts">
              <div><dt>Total</dt><dd>{d.counts.total}</dd></div><div><dt>Pending</dt><dd>{d.counts.pending}</dd></div>
              <div><dt>Approved</dt><dd>{d.counts.approved}</dd></div><div><dt>Rejected</dt><dd>{d.counts.rejected}</dd></div>
            </dl>
            {d.kind !== "golden" && <Meter label={"Review progress for " + d.name} value={share} detail={d.counts.approved + d.counts.rejected + " of " + d.counts.total + " reviewed"} />}
          </li>;
        })}</ul>}
      {query.hasNextPage && <button className="button secondary" disabled={query.isFetchingNextPage} onClick={() => void query.fetchNextPage()}>
        {query.isFetchingNextPage ? "Loading…" : "Load more datasets"}</button>}
      {query.isFetchNextPageError && <p className="notice" role="alert">{uiError(query.error)}</p>}
    </section>
  );
}
