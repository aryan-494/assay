"use client";

import { useEffect, useRef, type ReactNode } from "react";
import { CASE_TYPE_LABEL, STATUS_LABEL, percent } from "@/lib/eval-logic";
import type { CaseType, ReviewStatus } from "@/lib/eval-contract";

export function StatusPill({ status }: { status: ReviewStatus }) {
  return <span className={"status-pill eval-status eval-status-" + status}>{STATUS_LABEL[status]}</span>;
}
export function TypePill({ type }: { type: CaseType }) {
  return <span className="status-pill eval-type">{CASE_TYPE_LABEL[type]}</span>;
}
/** A meter with a text equivalent, so the figure is never conveyed by colour alone. */
export function Meter({ label, value, detail }: { label: string; value: number; detail: string }) {
  const pct = Math.max(0, Math.min(1, value));
  return (
    <div className="eval-meter">
      <div className="eval-meter-head"><span>{label}</span><span className="muted">{detail}</span></div>
      <div className="eval-meter-track" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100}
        aria-valuenow={Math.round(pct * 100)} aria-valuetext={detail + " (" + percent(pct) + ")"}>
        <div className="eval-meter-fill" style={{ width: pct * 100 + "%" }} />
      </div>
    </div>
  );
}

/** Native modal dialog: focus is trapped, Escape closes, focus returns to the opener. */
export function Modal({ open, title, onClose, children }: { open: boolean; title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  const opener = useRef<Element | null>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) { opener.current = document.activeElement; dialog.showModal(); }
    if (!open && dialog.open) { dialog.close(); (opener.current as HTMLElement | null)?.focus?.(); }
  }, [open]);
  return (
    <dialog ref={ref} className="eval-dialog" aria-labelledby="eval-dialog-title" onCancel={e => { e.preventDefault(); onClose(); }}>
      {open && <div className="eval-dialog-body"><h2 id="eval-dialog-title">{title}</h2>{children}</div>}
    </dialog>
  );
}
export const dateTime = (value: string) =>
  new Intl.DateTimeFormat(undefined, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(new Date(value));
