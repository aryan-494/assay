"use client";

import { useMutation } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { ApiError } from "@/lib/api-client";
import type { CaseType, DatasetDetail, ReviewStatus } from "@/lib/eval-contract";
import { CASE_TYPES, REVIEW_STATUSES } from "@/lib/eval-contract";
import { CASE_TYPE_LABEL, freezeReadiness, LINEAGE_RE, percent, problemLabel, reviewedShare, STATUS_LABEL, suggestLineage, typeDistribution } from "@/lib/eval-logic";
import { uiError } from "@/lib/ui-errors";
import { useWorkspace } from "@/components/workspace/workspace-context";
import { dateTime, Meter, Modal, StatusPill, TypePill } from "./ui";
import { useCases, useDataset, useEvalScope, useInvalidateEval } from "./use-eval";

export function DatasetView({ did }: { did: string }) {
  const ws = useWorkspace();
  const query = useDataset(did);
  if (query.isPending) return <div className="panel empty-panel" role="status">Loading dataset…</div>;
  if (query.isError) return <div className="panel empty-panel"><p role="alert">{uiError(query.error)}</p>
    <div className="eval-actions"><button className="button secondary" onClick={() => void query.refetch()}>Try again</button>
    <Link className="button ghost" href={"/" + ws.id + "/evaluation"}>All datasets</Link></div></div>;
  const d = query.data;
  const golden = d.kind === "golden";
  return (
    <section className="eval-page" aria-labelledby="dataset-title">
      <nav aria-label="Breadcrumb" className="eval-crumbs"><Link href={"/" + ws.id + "/evaluation"}>Datasets</Link><span aria-hidden="true"> / </span><span>{d.name}</span></nav>
      <div className="eval-header">
        <div>
          <h1 id="dataset-title">{d.name}</h1>
          <p className="muted">{golden ? `Golden dataset, version ${d.version}` : d.frozenAt ? "Frozen dataset" : "Candidate dataset (untrusted until reviewed)"}</p>
        </div>
        {golden && <ExportButton did={did} />}
      </div>
      {d.frozenAt && <div className="notice eval-frozen" role="note"><strong>Frozen and immutable.</strong> Frozen {dateTime(d.frozenAt)}. Cases cannot be edited, added or removed.
        {d.sourceDatasetId && <> Promoted from <Link href={"/" + ws.id + "/evaluation/" + d.sourceDatasetId}>its candidate dataset</Link>.</>}</div>}
      <Stats d={d} />
      {!golden && <GenerationPanel d={d} />}
      {golden && d.golden && <div className="panel eval-panel"><h2>Provenance</h2><dl className="eval-facts">
        <div><dt>Cases</dt><dd>{d.golden.caseCount}</dd></div><div><dt>Documents</dt><dd>{d.golden.documents}</dd></div>
        <div><dt>Corpus version</dt><dd>{d.golden.corpusVersion ?? "unknown"}</dd></div><div><dt>Source dataset</dt><dd>{d.golden.sourceDatasetName ?? "unknown"}</dd></div>
        <div><dt>Approved-set hash</dt><dd><code>{d.snapshotSha256?.slice(0, 16)}…</code></dd></div></dl></div>}
      {!golden && !d.frozenAt && <FreezePanel d={d} />}
      {!golden && d.goldenDescendants.length > 0 && <div className="panel eval-panel"><h2>Frozen versions</h2><ul className="eval-plain-list">
        {d.goldenDescendants.map(g => <li key={g.id}><Link href={"/" + ws.id + "/evaluation/" + g.id}>{g.name}</Link> <span className="muted">frozen {dateTime(g.frozenAt)}</span></li>)}</ul></div>}
      <CaseQueue d={d} />
    </section>
  );
}

function Stats({ d }: { d: DatasetDetail }) {
  return (
    <div className="eval-grid">
      <div className="panel eval-panel">
        <h2>Review progress</h2>
        <dl className="eval-counts"><div><dt>Total</dt><dd>{d.stats.total}</dd></div><div><dt>Pending</dt><dd>{d.stats.pending}</dd></div>
          <div><dt>Approved</dt><dd>{d.stats.approved}</dd></div><div><dt>Rejected</dt><dd>{d.stats.rejected}</dd></div></dl>
        <Meter label="Reviewed" value={reviewedShare(d)} detail={d.stats.approved + d.stats.rejected + " of " + d.stats.total + " reviewed"} />
      </div>
      <div className="panel eval-panel">
        <h2>Question types</h2>
        <ul className="eval-plain-list">{typeDistribution(d).map(t => <li key={t.type}>
          <Meter label={t.label} value={t.share} detail={t.total + " cases · " + t.approved + " approved · " + percent(t.share)} /></li>)}</ul>
      </div>
    </div>
  );
}

function GenerationPanel({ d }: { d: DatasetDetail }) {
  const g = d.generation;
  return (
    <div className="panel eval-panel">
      <h2>Generation</h2>
      {!g ? <p className="muted">No generation job is recorded for this dataset.</p> : <>
        <p role="status">Job <strong>{g.status}</strong>{g.target !== null && <> · target {g.target} cases</>} · attempt {g.attempts} of {g.maxAttempts} · started {dateTime(g.createdAt)}{g.finishedAt ? " · finished " + dateTime(g.finishedAt) : ""}</p>
        {g.lastError && <p className="muted eval-mono">{g.lastError}</p>}
        {g.ledger.length > 0 && <table className="eval-table"><caption className="sr-only">Candidate outcomes</caption><thead><tr><th scope="col">Outcome</th><th scope="col">Reason</th><th scope="col">Count</th></tr></thead>
          <tbody>{g.ledger.map((e, i) => <tr key={i}><td>{e.outcome}</td><td>{e.reason ?? "-"}</td><td>{e.count}</td></tr>)}</tbody></table>}</>}
    </div>
  );
}

function CaseQueue({ d }: { d: DatasetDetail }) {
  const ws = useWorkspace();
  const [status, setStatus] = useState<ReviewStatus | "">(d.kind === "golden" ? "" : "pending");
  const [type, setType] = useState<CaseType | "">("");
  const query = useCases(d.id, status, type);
  const items = query.data?.pages.flatMap(p => p.items) ?? [];
  return (
    <div className="panel eval-panel" aria-labelledby="queue-title">
      <div className="eval-queue-head">
        <h2 id="queue-title">{d.kind === "golden" ? "Cases" : "Review queue"}</h2>
        <div className="eval-filters">
          <label>Status <select className="input" value={status} onChange={e => setStatus(e.target.value as ReviewStatus | "")}>
            <option value="">All</option>{REVIEW_STATUSES.map(s => <option key={s} value={s}>{STATUS_LABEL[s]}</option>)}</select></label>
          <label>Type <select className="input" value={type} onChange={e => setType(e.target.value as CaseType | "")}>
            <option value="">All</option>{CASE_TYPES.map(t => <option key={t} value={t}>{CASE_TYPE_LABEL[t]}</option>)}</select></label>
        </div>
      </div>
      {query.isPending ? <p role="status" className="muted">Loading cases…</p>
      : query.isError ? <div><p role="alert">{uiError(query.error)}</p><button className="button secondary" onClick={() => void query.refetch()}>Try again</button></div>
      : items.length === 0 ? <p className="muted">{status === "pending" && d.stats.total > 0 ? "Nothing is waiting for review. Change the filter to see decided cases." : "No cases match these filters."}</p>
      : <ul className="eval-case-list">{items.map(c => <li key={c.id}>
          <Link className="eval-case-row" href={"/" + ws.id + "/evaluation/" + d.id + "/cases/" + c.id}>
            <span className="eval-case-question">{c.question}</span>
            <span className="eval-case-meta"><TypePill type={c.caseType} /><StatusPill status={c.reviewStatus} /><span className="muted">{c.evidenceCount} span{c.evidenceCount === 1 ? "" : "s"}</span></span>
          </Link></li>)}</ul>}
      {query.hasNextPage && <button className="button secondary" disabled={query.isFetchingNextPage} onClick={() => void query.fetchNextPage()}>
        {query.isFetchingNextPage ? "Loading…" : "Load more cases"}</button>}
    </div>
  );
}

function ExportButton({ did }: { did: string }) {
  const { api, ws } = useEvalScope();
  const [done, setDone] = useState<{ name: string; sha: string } | null>(null);
  const run = useMutation({
    mutationFn: async () => {
      const file = await api.exportGolden(ws.id, did);
      const url = URL.createObjectURL(new Blob([file.text], { type: "application/json" }));
      try {
        const a = document.createElement("a");
        a.href = url; a.download = file.name + ".json"; document.body.append(a); a.click(); a.remove();
      } finally { setTimeout(() => URL.revokeObjectURL(url), 10_000); }
      return { name: file.name, sha: file.contentSha256 };
    },
    onSuccess: setDone,
  });
  return (
    <div className="eval-export">
      <button className="button" disabled={run.isPending} onClick={() => run.mutate()} type="button">{run.isPending ? "Preparing…" : "Export golden JSON"}</button>
      <div aria-live="polite">
        {run.isError && <p className="notice" role="alert">{uiError(run.error)}</p>}
        {done && <p className="muted">Saved <code>{done.name}.json</code>. Integrity hash verified: <code>{done.sha.slice(0, 16)}…</code>. Place it in <code>eval/golden/</code>.</p>}
      </div>
    </div>
  );
}

function FreezePanel({ d }: { d: DatasetDetail }) {
  const ws = useWorkspace();
  const [open, setOpen] = useState(false);
  const ready = freezeReadiness(d, ws.role);
  return (
    <div className="panel eval-panel">
      <h2>Golden dataset</h2>
      <p className="muted">Freezing copies the {d.stats.approved} approved case{d.stats.approved === 1 ? "" : "s"} into a new, immutable golden dataset. This candidate dataset stays open for more review.</p>
      {ready.blocking.length > 0 && <ul className="eval-plain-list muted">{ready.blocking.map(b => <li key={b}>{b}</li>)}</ul>}
      {ready.warnings.length > 0 && <ul className="eval-plain-list eval-warn">{ready.warnings.map(b => <li key={b}>{b}</li>)}</ul>}
      <button className="button" type="button" disabled={!ready.canFreeze} onClick={() => setOpen(true)}>Freeze as golden dataset…</button>
      <FreezeDialog d={d} open={open} onClose={() => setOpen(false)} warnings={ready.warnings} />
    </div>
  );
}

function FreezeDialog({ d, open, onClose, warnings }: { d: DatasetDetail; open: boolean; onClose: () => void; warnings: string[] }) {
  const { api, ws } = useEvalScope();
  const router = useRouter();
  const invalidate = useInvalidateEval();
  const [lineage, setLineage] = useState(() => suggestLineage(d.name));
  const [typed, setTyped] = useState("");
  const valid = LINEAGE_RE.test(lineage);
  const freeze = useMutation({
    mutationFn: () => api.promoteDataset(ws.id, d.id, { lineage, approvalSnapshot: d.approvalSnapshot, expectedApproved: d.stats.approved }),
    onSuccess: r => { invalidate(d.id); router.push("/" + ws.id + "/evaluation/" + r.id); },
    onError: error => { if (error instanceof ApiError && error.code === "snapshot_changed") invalidate(d.id); },
  });
  const err = freeze.error;
  return (
    <Modal open={open} title="Freeze golden dataset" onClose={() => { if (!freeze.isPending) { setTyped(""); freeze.reset(); onClose(); } }}>
      <form className="eval-form" onSubmit={e => { e.preventDefault(); if (valid && typed === lineage) freeze.mutate(); }}>
        <p>You are about to create <strong>{lineage || "…"}-v?</strong> from <strong>{d.stats.approved}</strong> human-approved cases. The new dataset can never be edited, added to or deleted from. Evidence is re-checked against the source documents first.</p>
        {warnings.length > 0 && <ul className="eval-plain-list eval-warn">{warnings.map(w => <li key={w}>{w}</li>)}</ul>}
        <div className="field"><label htmlFor="lineage">Golden dataset name</label>
          <input id="lineage" className="input" value={lineage} onChange={e => setLineage(e.target.value.trim())} aria-invalid={!valid} aria-describedby="lineage-help" autoComplete="off" />
          <small id="lineage-help" className={valid ? "muted" : "field-error"}>Lowercase letters, digits and hyphens, 3-40 characters. The version number is added automatically.</small></div>
        <div className="field"><label htmlFor="confirm-name">Type <code>{lineage}</code> to confirm</label>
          <input id="confirm-name" className="input" value={typed} onChange={e => setTyped(e.target.value)} autoComplete="off" /></div>
        <div aria-live="assertive">
          {err && <div className="notice" role="alert"><p>{uiError(err)}</p>
            {err instanceof ApiError && err.problems.length > 0 && <ul className="eval-plain-list">{err.problems.slice(0, 8).map((p, i) => <li key={i}>Case {p.caseId?.slice(0, 8)}: {problemLabel(p.problem ?? "")}</li>)}
              {err.problems.length > 8 && <li>and {err.problems.length - 8} more</li>}</ul>}</div>}
        </div>
        <div className="eval-actions">
          <button className="button secondary" type="button" disabled={freeze.isPending} onClick={() => { setTyped(""); freeze.reset(); onClose(); }}>Cancel</button>
          <button className="button" type="submit" disabled={!valid || typed !== lineage || freeze.isPending}>{freeze.isPending ? "Freezing…" : "Freeze dataset"}</button>
        </div>
      </form>
    </Modal>
  );
}
