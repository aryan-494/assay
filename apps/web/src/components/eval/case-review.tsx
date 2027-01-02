"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { ApiError } from "@/lib/api-client";
import { CASE_TYPES, type CaseDetail, type CaseType } from "@/lib/eval-contract";
import {
  allEvidenceValid, CASE_TYPE_LABEL, checklistComplete, checklistFor, checklistPayload, draftChanged, EVIDENCE_MESSAGE, evidenceSegments,
  problemLabel, validateDraft, type Draft,
} from "@/lib/eval-logic";
import { queryKeys } from "@/lib/query-keys";
import { uiError } from "@/lib/ui-errors";
import { useWorkspace } from "@/components/workspace/workspace-context";
import { dateTime, StatusPill, TypePill } from "./ui";
import { useCase, useEvalScope, useInvalidateEval } from "./use-eval";

export function CaseReview({ did, cid }: { did: string; cid: string }) {
  const ws = useWorkspace();
  const query = useCase(did, cid);
  const back = "/" + ws.id + "/evaluation/" + did;
  if (query.isPending) return <div className="panel empty-panel" role="status">Loading case…</div>;
  if (query.isError) return <div className="panel empty-panel"><p role="alert">{uiError(query.error)}</p>
    <div className="eval-actions"><button className="button secondary" onClick={() => void query.refetch()}>Try again</button><Link className="button ghost" href={back}>Back to dataset</Link></div></div>;
  // Remounting on revision resets every local draft to what the server now holds.
  return <CaseForm key={query.data.id + ":" + query.data.revision} c={query.data} did={did} back={back} />;
}

function CaseForm({ c, did, back }: { c: CaseDetail; did: string; back: string }) {
  const { api, account, ws } = useEvalScope();
  const router = useRouter();
  const client = useQueryClient();
  const invalidate = useInvalidateEval();
  const canReview = ws.role !== "viewer" && !c.datasetFrozen;
  const original: Draft = { question: c.question, referenceAnswer: c.referenceAnswer ?? "", caseType: c.caseType, reviewNote: c.reviewNote ?? "" };
  const [draft, setDraft] = useState<Draft>(original);
  const [checks, setChecks] = useState<Record<string, boolean>>({});
  const [rejectReason, setRejectReason] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const errors = validateDraft(c.caseType, draft, c.evidenceCount);
  const dirty = draftChanged(original, draft);
  const hasErrors = Object.keys(errors).length > 0;
  const evidenceOk = c.caseType === "unanswerable" ? c.evidenceCount === 0 : c.evidenceShapeProblem === null && c.evidenceCount > 0 && allEvidenceValid(c.evidence);

  const put = (next: CaseDetail) => {
    client.setQueryData(queryKeys.evalCase(account, ws.id, did, c.id), next);
    void client.invalidateQueries({ queryKey: ["account", account, "workspace", ws.id, "eval", "dataset", did, "cases"] });
    invalidate(did);
  };
  const failed = (error: unknown) => {
    if (error instanceof ApiError && (error.code === "stale_revision" || error.code === "evidence_changed" || error.code === "invalid_transition")) {
      setNote(uiError(error));
      void client.invalidateQueries({ queryKey: queryKeys.evalCase(account, ws.id, did, c.id) });
      invalidate(did);
    }
  };
  const common = { onSuccess: put, onError: failed };
  const save = useMutation({ ...common, mutationFn: () => api.editCase(ws.id, did, c.id, {
    revision: c.revision,
    ...(draft.question.trim() !== c.question ? { question: draft.question.trim() } : {}),
    ...(c.caseType !== "unanswerable" && draft.referenceAnswer.trim() !== (c.referenceAnswer ?? "") ? { referenceAnswer: draft.referenceAnswer.trim() } : {}),
    ...(c.caseType !== "unanswerable" && draft.caseType !== c.caseType ? { caseType: draft.caseType as "single_hop" | "multi_hop" } : {}),
    ...(draft.reviewNote.trim() !== (c.reviewNote ?? "") ? { reviewNote: draft.reviewNote.trim() || null } : {}),
  }) });
  const next = async () => {
    const page = await api.evalCases(ws.id, did, { status: "pending" });
    const target = page.items.find(i => i.id !== c.id);
    router.push(target ? "/" + ws.id + "/evaluation/" + did + "/cases/" + target.id : back);
  };
  const approve = useMutation({
    mutationFn: () => api.approveCase(ws.id, did, c.id, { revision: c.revision, checklist: checklistPayload(c.caseType, checks) }),
    onSuccess: async r => { put(r); await next(); }, onError: failed,
  });
  const reject = useMutation({
    mutationFn: () => api.rejectCase(ws.id, did, c.id, { revision: c.revision, ...(rejectReason.trim() ? { reason: rejectReason.trim() } : {}) }),
    onSuccess: async r => { put(r); await next(); }, onError: failed,
  });
  const reopen = useMutation({ ...common, mutationFn: () => api.reopenCase(ws.id, did, c.id, { revision: c.revision }) });
  const busy = save.isPending || approve.isPending || reject.isPending || reopen.isPending;
  const lastError = ([save.error, approve.error, reject.error, reopen.error].find(e => e !== null) ?? null) as Error | null;
  const set = <K extends keyof Draft>(k: K, v: Draft[K]) => setDraft(d => ({ ...d, [k]: v }));

  return (
    <section className="eval-page" aria-labelledby="case-title">
      <nav aria-label="Breadcrumb" className="eval-crumbs"><Link href={back}>Back to dataset</Link></nav>
      <div className="eval-header">
        <div><h1 id="case-title">Review case</h1>
          <p className="eval-case-meta"><TypePill type={c.caseType} /><StatusPill status={c.reviewStatus} /><span className="muted">revision {c.revision}</span></p></div>
      </div>
      {c.datasetFrozen && <div className="notice eval-frozen" role="note"><strong>Frozen.</strong> This case belongs to an immutable dataset and is read-only.</div>}
      {c.reviewStatus !== "pending" && c.reviewedAt && <p className="muted">{c.reviewStatus === "approved" ? "Approved" : "Rejected"} {dateTime(c.reviewedAt)} by reviewer {c.reviewedBy?.slice(0, 8)}.</p>}
      <div aria-live="polite">{note && <div className="notice" role="status">{note}</div>}</div>
      <div className="eval-review-grid">
        <div className="panel eval-panel">
          <h2>Question and reference answer</h2>
          <div className="eval-form">
            <div className="field"><label htmlFor="q">Question</label>
              <textarea id="q" className="input" rows={3} value={draft.question} disabled={!canReview || busy} onChange={e => set("question", e.target.value)}
                aria-invalid={!!errors.question} aria-describedby="q-err" />
              <span id="q-err" className="field-error">{errors.question}</span></div>
            {c.caseType !== "unanswerable" ? <>
              <div className="field"><label htmlFor="a">Reference answer</label>
                <textarea id="a" className="input" rows={5} value={draft.referenceAnswer} disabled={!canReview || busy} onChange={e => set("referenceAnswer", e.target.value)}
                  aria-invalid={!!errors.referenceAnswer} aria-describedby="a-err" /><span id="a-err" className="field-error">{errors.referenceAnswer}</span></div>
              <div className="field"><label htmlFor="t">Question type</label>
                <select id="t" className="input" value={draft.caseType} disabled={!canReview || busy} onChange={e => set("caseType", e.target.value as CaseType)} aria-describedby="t-err">
                  {CASE_TYPES.filter(t => t !== "unanswerable").map(t => <option key={t} value={t}>{CASE_TYPE_LABEL[t]}</option>)}</select>
                <span id="t-err" className="field-error">{errors.caseType}</span></div></>
            : <p className="muted">Unanswerable: the documents should not contain an answer, so there is no reference answer.</p>}
            <div className="field"><label htmlFor="n">Reviewer note (optional)</label>
              <textarea id="n" className="input" rows={2} value={draft.reviewNote} disabled={!canReview || busy} onChange={e => set("reviewNote", e.target.value)} aria-describedby="n-err" />
              <span id="n-err" className="field-error">{errors.reviewNote}</span></div>
            {canReview && <div className="eval-actions">
              <button className="button secondary" type="button" disabled={!dirty || hasErrors || busy} onClick={() => save.mutate()}>{save.isPending ? "Saving…" : "Save changes"}</button>
              {dirty && <button className="button ghost" type="button" disabled={busy} onClick={() => setDraft(original)}>Discard</button>}
            </div>}
            {canReview && c.reviewStatus === "approved" && <p className="muted">Editing the question, answer or type sends this case back to review.</p>}
          </div>
        </div>
        <EvidencePanel c={c} />
      </div>
      {canReview && <div className="panel eval-panel" aria-labelledby="decision-title">
        <h2 id="decision-title">Decision</h2>
        {c.reviewStatus === "pending" ? <>
          {dirty && <p className="muted">Save or discard your edits before deciding.</p>}
          {!evidenceOk && <p className="notice" role="alert">{c.caseType === "unanswerable" ? "This case has evidence attached, so it cannot be approved as unanswerable."
            : c.evidenceShapeProblem ? "The evidence does not fit the case type: " + problemLabel(c.evidenceShapeProblem) + "."
            : "Some evidence does not match its source document. Fix or reject the case; it cannot be approved."}</p>}
          <fieldset className="eval-checks" disabled={busy || dirty}><legend>I have checked that…</legend>
            {checklistFor(c.caseType).map(i => <label key={i.key} className="eval-check"><input type="checkbox" checked={checks[i.key] === true}
              onChange={e => setChecks(s => ({ ...s, [i.key]: e.target.checked }))} /><span>{i.label}</span></label>)}</fieldset>
          <div className="eval-actions">
            <button className="button" type="button" disabled={busy || dirty || hasErrors || !evidenceOk || !checklistComplete(c.caseType, checks)} onClick={() => approve.mutate()}>{approve.isPending ? "Approving…" : "Approve"}</button>
            <div className="field eval-reject"><label htmlFor="rr" className="sr-only">Reason for rejecting (optional)</label>
              <input id="rr" className="input" placeholder="Reason for rejecting (optional)" maxLength={1000} value={rejectReason} disabled={busy || dirty} onChange={e => setRejectReason(e.target.value)} /></div>
            <button className="button secondary" type="button" disabled={busy || dirty} onClick={() => reject.mutate()}>{reject.isPending ? "Rejecting…" : "Reject"}</button>
          </div></>
        : <div className="eval-actions"><p className="muted">This case is {c.reviewStatus}. Reopen it to change the decision.</p>
            <button className="button secondary" type="button" disabled={busy} onClick={() => reopen.mutate()}>{reopen.isPending ? "Reopening…" : "Reopen for review"}</button></div>}
        <div aria-live="assertive">{lastError && <div className="notice" role="alert"><p>{uiError(lastError)}</p>
          {lastError instanceof ApiError && lastError.problems.length > 0 && <ul className="eval-plain-list">{lastError.problems.map((p, i) => <li key={i}>{problemLabel(p.status ?? p.problem ?? "")}</li>)}</ul>}</div>}</div>
      </div>}
      <Provenance c={c} />
    </section>
  );
}

function EvidencePanel({ c }: { c: CaseDetail }) {
  return (
    <div className="panel eval-panel">
      <h2>Evidence</h2>
      {c.evidence.length === 0 ? <p className="muted">{c.caseType === "unanswerable" ? "No evidence is expected for an unanswerable case." : "This case has no evidence."}</p>
      : <ol className="eval-evidence">{c.evidence.map((e, i) => {
          const s = evidenceSegments(e);
          return <li key={e.id} className={"eval-evidence-item eval-evidence-" + (e.status === "valid" ? "valid" : "bad")}>
            <div className="eval-evidence-head"><strong>Span {i + 1}</strong><span>{e.filename ?? "unknown document"}</span>
              <span className="muted">characters {e.charStart}-{e.charEnd} · parse {e.parseVersion}</span></div>
            <p className="eval-evidence-status"><span aria-hidden="true">{e.status === "valid" ? "✓" : "⚠"}</span> {EVIDENCE_MESSAGE[e.status]}</p>
            <blockquote className="eval-excerpt">{s.before && <span className="eval-context">…{s.before}</span>}<mark>{s.match}</mark>{s.after && <span className="eval-context">{s.after}…</span>}</blockquote>
          </li>;
        })}</ol>}
    </div>
  );
}

function Provenance({ c }: { c: CaseDetail }) {
  const p = c.provenance;
  const group = (title: string, facts: Record<string, string | number | boolean | null>) => Object.keys(facts).length === 0 ? null :
    <div><h3>{title}</h3><dl className="eval-facts">{Object.entries(facts).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{String(v)}</dd></div>)}</dl></div>;
  return (
    <details className="panel eval-panel">
      <summary>How this candidate was generated</summary>
      <p className="muted">Generated by {p.generator.model ?? "unknown model"} with prompt {p.promptVersion ?? "unknown"}. The critic's verdict is shown for context only; it never approves a case.</p>
      {group("Critic", p.critic)}{group("Support check", p.support)}{group("Retrieval", p.retrieval)}{group("Duplicate check", p.dedup)}
      {c.sourceCaseId && <p className="muted">Copied from candidate {c.sourceCaseId.slice(0, 8)}.</p>}
    </details>
  );
}
