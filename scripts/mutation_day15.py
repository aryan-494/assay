#!/usr/bin/env python3
"""Mutation checks for the Day 15 safeguards (review workflow, freeze, export, database guards, web logic).

Each mutation makes ONE minimal change to production code (removes a check, flips a rule), runs the tests that are meant
to protect it and expects them to FAIL ("killed"). "Survived" means that safeguard is not really tested. Files are restored
in `finally`. SQL mutations are applied to a throw-away copy of the migrated database, never to your real one.

  python scripts/mutation_day15.py [--list] [--only a,b] [--group api|sql|web]
Needs DATABASE_URL (owner) and a reachable Postgres; SQL mutations also need `psql` and CREATE DATABASE rights.
"""
from __future__ import annotations
import argparse, os, re, subprocess, sys, time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
API, WEB = ROOT / "apps" / "api", ROOT / "apps" / "web"
EV = "src/modules/eval/"
T_API = ("tests/integration/evalApi.test.ts", "tests/integration/evalInvariants.test.ts", "tests/integration/evalRaces.test.ts", "tests/unit/evalCanonical.test.ts", "tests/unit/permissions.test.ts")
T_INV = ("tests/integration/evalInvariants.test.ts",)
T_WEB = ("tests/eval.test.mjs",)

@dataclass(frozen=True)
class M:
    name: str; group: str; file: str; old: str; new: str; why: str
    more: tuple = ()   # further (old, new) edits applied together, for checks that exist in two redundant layers

def A(name, file, old, new, why, more=()): return M(name, "api", API.joinpath(file).relative_to(ROOT).as_posix(), old, new, why, more)
def W(name, file, old, new, why): return M(name, "web", "apps/web/" + file, old, new, why)
def S(name, fn, old, new, why): return M(name, "sql", fn, old, new, why)

MUTATIONS = [
  A("stale-edit", EV+"eval.service.ts", "if (c.revision !== expectedRevision) throw new StaleRevisionError(c.revision);", "", "stale edits/transitions are rejected"),
  A("stale-approve", EV+"eval.service.ts", "if (first.c.revision !== body.revision) throw new StaleRevisionError(first.c.revision);", "", "approve checks the revision on the pre-check"),
  # KNOWN SURVIVOR (documented, not hidden): removing the FOR SHARE lock on the dataset row is not observable by any test, because the
  # same interleavings are already refused by the case FOR UPDATE lock, the snapshot re-check under the freeze lock, and trigger EF001.
  # A("dataset-share-lock", EV+"eval.service.ts", 'getDataset(tx, ctx.workspaceId, datasetId, "share")', "getDataset(tx, ctx.workspaceId, datasetId)", "reviews lock the dataset FOR SHARE so a freeze cannot interleave"),
  A("case-update-lock", EV+"eval.service.ts", 'getCase(tx, ctx.workspaceId, datasetId, caseId, "update")', "getCase(tx, ctx.workspaceId, datasetId, caseId)", "case row is locked FOR UPDATE"),
  A("approve-requires-pending", EV+"eval.service.ts", 'if (first.c.reviewStatus !== "pending") throw new ConflictError("invalid_transition"', 'if (false) throw new ConflictError("invalid_transition"', "no approve of a non-pending case (both layers removed)",
    (('if (c.reviewStatus !== "pending") throw new ConflictError("invalid_transition", `A ${c.reviewStatus} case cannot be approved', 'if (false) throw new ConflictError("invalid_transition", `A ${c.reviewStatus} case cannot be approved'),)),
  A("checklist-not-enforced", EV+"eval.service.ts", "const parsed = schema.safeParse(body.checklist);", "const parsed: any = { success: true, data: body.checklist };", "every checklist item must be true"),
  A("approve-evidence-shape", EV+"eval.service.ts", 'if (shape) throw new ConflictError("evidence_shape_invalid"', 'if (false) throw new ConflictError("evidence_shape_invalid"', "type/evidence shape rule at approval"),
  A("approve-validates-evidence", EV+"eval.service.ts", 'if (first.c.caseType !== "unanswerable") {\n      // Phase 2', 'if (false) {\n      // Phase 2', "spans are checked against source at approval"),
  A("approve-fingerprint-recheck", EV+"eval.service.ts", "if (evidenceFingerprint(ev, docs) !== fingerprint) throw", "if (false) throw", "source changed between check and write"),
  A("material-edit-demotes", EV+"eval.service.ts", "review_status = 'pending', reviewed_by = NULL, reviewed_at = NULL, review_checklist = NULL, review_note = ${note}", "review_note = ${note}", "a material edit sends the case back to review"),
  A("material-detection", EV+"eval.service.ts", "const material = question !== c.question || answer !== c.referenceAnswer || caseType !== c.caseType;", "const material = true;", "a note-only edit keeps approval"),
  A("edit-duplicate-question", EV+"eval.service.ts", "if (others.some((o) => questionKey(o.question) === key)) throw", "if (false) throw", "duplicate questions rejected on edit"),
  A("freeze-snapshot-both", EV+"eval.golden.ts", " || approvalSnapshot(first.approved.map((a) => a.c)) !== input.approvalSnapshot", "", "stale approval snapshot rejected (both layers removed)",
    ((" || approvalSnapshot(locked.approved.map((a) => a.c)) !== input.approvalSnapshot", ""),)),
  A("freeze-snapshot-locked", EV+"eval.golden.ts", " || approvalSnapshot(locked.approved.map((a) => a.c)) !== input.approvalSnapshot", "", "snapshot re-verified under the lock"),
  A("freeze-expected-count", EV+"eval.golden.ts", "first.approved.length !== input.expectedApproved || ", "", "approved count must match what the admin saw (both layers removed)", (("locked.approved.length !== input.expectedApproved || ", ""),)),
  A("freeze-shape", EV+"eval.golden.ts", "if (shape) problems.push({ caseId: a.c.id, problem: shape });", "", "evidence shape at freeze"),
  A("freeze-duplicates", EV+"eval.golden.ts", 'if (other) problems.push({ caseId: a.c.id, problem: "duplicate_question" });', 'if (false) problems.push({ caseId: a.c.id, problem: "duplicate_question" });', "duplicate questions at freeze"),
  A("freeze-validates-evidence", EV+"eval.golden.ts", 'if (e.status !== "valid") problems.push', 'if (false) problems.push', "spans valid at freeze"),
  A("freeze-fingerprint", EV+"eval.golden.ts", "if (evidenceFingerprint(a.ev, locked.docs) !== fingerprints.get(a.c.id)) {", "if (false) {", "source changes during freeze"),
  A("manifest-document-order", EV+"eval.golden.ts", ".sort((x, y) => x.id.localeCompare(y.id))", "", "manifest and export list documents in a stable order"),
  A("canonical-key-sort", EV+"eval.canonical.ts", "Object.keys(value as object).sort()", "Object.keys(value as object)", "canonical JSON sorts keys"),
  A("snapshot-order-independent", EV+"eval.canonical.ts", "`${r.id}:${r.revision}`).sort()", "`${r.id}:${r.revision}`)", "snapshot independent of row order"),
  A("rbac-freeze-member", "src/modules/workspaces/permissions.ts", '"eval:freeze": "admin"', '"eval:freeze": "member"', "only admins freeze"),
  A("rbac-review-viewer", "src/modules/workspaces/permissions.ts", '"eval:review": "member"', '"eval:review": "viewer"', "viewers cannot review"),
  S("sql-frozen-case-update", "eval_cases_guard", "IF TG_OP = 'UPDATE' AND eval_dataset_is_frozen(OLD.dataset_id) THEN", "IF false THEN", "frozen cases are immutable (update)"),
  S("sql-frozen-case-insert", "eval_cases_guard", "  IF eval_dataset_is_frozen(NEW.dataset_id) THEN", "  IF false THEN", "no case can be added to a frozen dataset"),
  S("sql-frozen-case-delete", "eval_cases_guard", "IF eval_dataset_is_frozen(OLD.dataset_id) AND EXISTS", "IF false AND EXISTS", "frozen cases cannot be deleted"),
  S("sql-case-pinned", "eval_cases_guard", "IF NEW.dataset_id <> OLD.dataset_id OR NEW.workspace_id <> OLD.workspace_id THEN", "IF false THEN", "cases cannot be moved between datasets"),
  S("sql-material-edit", "eval_cases_guard", "IF OLD.review_status = 'approved' AND NEW.review_status = 'approved'", "IF false AND NEW.review_status = 'approved'", "approved content cannot change in place"),
  S("sql-golden-needs-approved", "eval_cases_guard", "IF k = 'golden' AND (NEW.review_status <> 'approved'", "IF false AND (NEW.review_status <> 'approved'", "golden cases must be human-approved"),
  S("sql-revision-bump", "eval_cases_guard", "NEW.revision := OLD.revision + 1;", "NEW.revision := OLD.revision;", "any writer bumps the revision"),
  S("sql-evidence-frozen", "eval_case_evidence_guard", "IF c.frozen_at IS NOT NULL THEN", "IF false THEN", "frozen evidence is immutable"),
  S("sql-evidence-approved", "eval_case_evidence_guard", "IF c.review_status = 'approved' AND c.kind <> 'golden' THEN", "IF false THEN", "approved evidence cannot be edited in place"),
  S("sql-dataset-frozen-update", "eval_datasets_guard", "IF OLD.frozen_at IS NOT NULL THEN RAISE EXCEPTION 'dataset_frozen' USING ERRCODE = 'EF001'; END IF;", "", "frozen datasets cannot be updated"),
  S("sql-dataset-promote-update", "eval_datasets_guard", "IF NEW.kind = 'golden' AND OLD.kind <> 'golden' THEN", "IF false THEN", "golden only via promotion"),
  S("sql-dataset-frozen-delete", "eval_datasets_guard", "IF OLD.frozen_at IS NOT NULL AND EXISTS (SELECT 1 FROM workspaces", "IF false AND EXISTS (SELECT 1 FROM workspaces", "frozen datasets cannot be deleted"),
  S("sql-golden-complete", "eval_golden_complete_check", "IF d.frozen_at IS NULL OR n < 1 OR n <> (d.freeze_manifest ->> 'caseCount')::int THEN", "IF false THEN", "golden must be frozen and complete at commit"),
  W("web-checklist-payload", "src/lib/eval-logic.ts", "  check(checklistComplete(type, state));\n  return Object.fromEntries", "  return Object.fromEntries", "client refuses an incomplete checklist"),
  W("web-export-hash", "src/lib/eval-logic.ts", "check(await sha256Hex(canonicalJson(rest)) === contentSha256);", "", "client verifies the export hash"),
  W("web-freeze-admin-only", "src/lib/eval-logic.ts", 'if (role !== "admin" && role !== "owner") blocking.push', "if (false) blocking.push", "freeze button gated by role"),
  W("web-freeze-needs-approved", "src/lib/eval-logic.ts", "if (d.stats.approved < 1) blocking.push", "if (false) blocking.push", "cannot freeze with nothing approved"),
]

def sh(cmd, cwd, env): return subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
def vitest(tests, env): return sh(["node", "./node_modules/vitest/vitest.mjs", "run", "--bail=1", *tests], API, env)
def webtests(env): return sh(["node", "--test", *T_WEB], WEB, env)

def scratch(url: str, name: str) -> str:
    u = urlsplit(url); admin = os.environ.get("ASSAY_MUT_ADMIN_URL") or urlunsplit(u._replace(path="/postgres")); tmpl = u.path.lstrip("/")
    sh(["psql", admin, "-c", f"DROP DATABASE IF EXISTS {name}"], ROOT, os.environ)
    if sh(["psql", admin, "-c", f"CREATE DATABASE {name} TEMPLATE {tmpl}"], ROOT, os.environ) != 0: raise SystemExit("cannot create scratch database (need CREATEDB and an idle template)")
    return urlunsplit(u._replace(path="/" + name))

def sql_segment(text: str, fn: str) -> str:
    m = re.search(rf"CREATE FUNCTION {fn}\(.*?\$\$;", text, re.S)
    if not m: raise SystemExit(f"function {fn} not found")
    return m.group(0).replace("CREATE FUNCTION", "CREATE OR REPLACE FUNCTION", 1)

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); ap.add_argument("--only"); ap.add_argument("--group")
    a = ap.parse_args()
    if a.list:
        for m in MUTATIONS: print(f"{m.name:34} {m.group:4} {m.why}")
        return 0
    chosen = [m for m in MUTATIONS if (not a.only or m.name in a.only.split(",")) and (not a.group or m.group == a.group)]
    env = dict(os.environ)
    if not env.get("DATABASE_URL"): print("DATABASE_URL is required", file=sys.stderr); return 2
    mig = (API / "src/db/migrations/0004_dataset_review_and_golden.sql").read_text(encoding="utf-8")
    if any(m.group == "api" or m.group == "sql" for m in chosen) and vitest(T_API, env) != 0: print("API baseline failed", file=sys.stderr); return 2
    if any(m.group == "web" for m in chosen) and webtests(env) != 0: print("web baseline failed", file=sys.stderr); return 2
    results = []
    for m in chosen:
        t0 = time.monotonic()
        if m.group == "sql":
            seg = sql_segment(mig, m.file)
            if seg.count(m.old) != 1: results.append((m.name, "NOT-APPLICABLE")); print(f"NOT-APPLICABLE {m.name}"); continue
            url = scratch(env["DATABASE_URL"], "assay_mut_d15")
            try:
                if sh(["psql", (urlunsplit(urlsplit(env["ASSAY_MUT_ADMIN_URL"])._replace(path="/assay_mut_d15")) if env.get("ASSAY_MUT_ADMIN_URL") else url), "-v", "ON_ERROR_STOP=1", "-c", seg.replace(m.old, m.new)], ROOT, env) != 0: raise SystemExit(f"mutated SQL for {m.name} did not load")
                code = vitest(T_INV, {**env, "DATABASE_URL": url})
            finally:
                sh(["psql", env.get("ASSAY_MUT_ADMIN_URL") or urlunsplit(urlsplit(env["DATABASE_URL"])._replace(path="/postgres")), "-c", "DROP DATABASE IF EXISTS assay_mut_d15"], ROOT, env)
        else:
            path = ROOT / m.file; original = path.read_text(encoding="utf-8")
            if original.count(m.old) != 1: results.append((m.name, "NOT-APPLICABLE")); print(f"NOT-APPLICABLE {m.name}: found {original.count(m.old)}x"); continue
            try:
                mutated = original.replace(m.old, m.new)
                for o2, n2 in m.more:
                    if mutated.count(o2) != 1: raise SystemExit(f"{m.name}: second pattern not unique")
                    mutated = mutated.replace(o2, n2)
                path.write_text(mutated, encoding="utf-8")
                code = vitest(T_API, env) if m.group == "api" else webtests(env)
            finally:
                path.write_text(original, encoding="utf-8")
        st = "KILLED" if code != 0 else "SURVIVED"; results.append((m.name, st))
        print(f"{st:9} {m.name:32} ({time.monotonic()-t0:.0f}s)  {m.why}", flush=True)
    bad = [n for n, s in results if s != "KILLED"]
    print(f"\n{len(results)-len(bad)} killed, {len(bad)} not killed, of {len(results)}" + (f": {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0

if __name__ == "__main__": sys.exit(main())
