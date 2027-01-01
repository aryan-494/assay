#!/usr/bin/env python3
"""Mutation checks for the Day 14 safeguards.

Each mutation makes ONE deliberate, minimal change to production code (removing a check, flipping a rule), runs the
tests that are supposed to protect it, and expects them to FAIL ("killed"). A mutation that leaves the tests green
("survived") means that safeguard is not really tested. Files are always restored, even on Ctrl-C.

  python scripts/mutation_day14.py            run everything (needs DATABASE_URL_WORKER and DATABASE_URL_OWNER)
  python scripts/mutation_day14.py --list
  python scripts/mutation_day14.py --only g-verbatim,ledger-budget
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

AI = Path(__file__).resolve().parents[1] / "apps" / "ai"
SRC = AI / "src" / "evalrag_ai"
UNIT = "tests/unit/test_testgen_unit.py"
JOB = "tests/integration/test_testgen_job.py"
SAFE = "tests/integration/test_testgen_safety.py"


@dataclass(frozen=True)
class M:
    name: str
    file: str   # relative to apps/ai/src/evalrag_ai
    old: str
    new: str
    tests: tuple[str, ...]


MUTATIONS = [
    # --- evidence grounding
    M("g-verbatim", "testgen/grounding.py", "        if not inside:\n", "        if False:\n", (UNIT, SAFE)),
    M("g-unique-in-document", "testgen/grounding.py", "if len(_find_all(doc, q.quote)) > 1:  # also covers a repeat inside the passage", "if False:", (UNIT, SAFE)),
    M("g-integrity", "testgen/grounding.py", 'doc_text[p.char_start : p.char_end] != p.text:\n        raise GroundingError("source_mismatch")', 'doc_text[p.char_start : p.char_end] != p.text and False:\n        raise GroundingError("source_mismatch")', (UNIT,)),
    M("g-min-quote", "testgen/grounding.py", "MIN_QUOTE_CHARS = 25", "MIN_QUOTE_CHARS = 1", (UNIT, SAFE)),
    M("g-overlap", "testgen/grounding.py", "b.char_start < a.char_end", "False", (UNIT, SAFE)),
    M("g-multi-uses-all-passages", "testgen/grounding.py", "if used != {p.n for p in passages} or len(passages) < 2:", "if False:", (UNIT, SAFE)),
    M("g-single-one-passage", "testgen/grounding.py", "if case_type == \"single_hop\" and len(used) != 1:", "if False:", (UNIT, SAFE)),
    # --- strict parsing and critic decisions
    M("p-exact-keys", "testgen/schemas.py", "    if set(value) != keys:\n        _fail(\"fields\")", "    if False:\n        _fail(\"fields\")", (UNIT, SAFE)),
    M("p-real-booleans", "testgen/schemas.py", "    if not isinstance(v, bool):\n        _fail(f\"{key}_type\")", "    if False:\n        _fail(f\"{key}_type\")", (UNIT, SAFE)),
    M("p-quote-not-stripped", "testgen/schemas.py", " or q != q.strip():", ":", (UNIT,)),
    M("p-support-coherent", "testgen/schemas.py", "if sufficient != bool(sup):", "if False:", (UNIT, SAFE)),
    M("c-answerable", "testgen/schemas.py", "    if not c.answerable:\n        return \"critic_not_answerable\"", "    if False:\n        return \"critic_not_answerable\"", (SAFE,)),
    M("c-evidence-sufficient", "testgen/schemas.py", "    if not c.evidence_sufficient:", "    if False:", (SAFE,)),
    M("c-ambiguous", "testgen/schemas.py", "    if c.ambiguous:\n        return \"critic_ambiguous\"\n    if c.answer_leakage:", "    if False:\n        return \"critic_ambiguous\"\n    if c.answer_leakage:", (SAFE,)),
    M("c-leakage", "testgen/schemas.py", "    if c.answer_leakage:", "    if False:", (SAFE,)),
    M("c-trivial", "testgen/schemas.py", "    if c.trivial:\n        return \"critic_trivial\"\n    if not c.answer_correct:", "    if False:\n        return \"critic_trivial\"\n    if not c.answer_correct:", (SAFE,)),
    M("c-answer-correct", "testgen/schemas.py", "    if not c.answer_correct:", "    if False:", (SAFE,)),
    M("c-multi-hop", "testgen/schemas.py", "if case_type == \"multi_hop\" and c.single_passage_sufficient:", "if False:", (UNIT, SAFE)),
    M("c-unans-answerable", "testgen/schemas.py", "    if c.answerable:\n        return \"critic_answerable\"", "    if False:\n        return \"critic_answerable\"", (SAFE,)),
    M("c-unans-on-topic", "testgen/schemas.py", "    if not c.on_topic:", "    if False:", (SAFE,)),
    # --- model-call loop
    M("repair-unbounded", "testgen/llmcall.py", "for attempt in range(repairs + 1):", "for attempt in range(repairs + 2):", (UNIT, SAFE)),
    M("ledger-budget", "testgen/llmcall.py", "            if self.calls >= self.max_calls:", "            if False:", (UNIT, JOB)),
    M("ledger-counts-previous-attempts", "testgen/llmcall.py", 'conn.execute("SELECT count(*) AS n FROM llm_calls WHERE job_id = %s", (job_id,)).fetchone()["n"]', "0", (JOB,)),
    M("ledger-records-job", "testgen/llmcall.py", "(self._ws, self._job, purpose,", "(self._ws, None, purpose,", (JOB,)),
    M("truncated-accepted", "testgen/llmcall.py", 'if done.finish_reason == "length":', "if False:", (UNIT,)),
    M("tx-open-during-model-call", "testgen/llmcall.py", "        started = time.monotonic()\n        try:\n            text, done = _collect(llm, request)", "        started = time.monotonic()\n        ledger._conn.execute('BEGIN')\n        try:\n            text, done = _collect(llm, request)", (JOB,)),
    # --- generator rules
    M("dedup-exact", "testgen/generator.py", "        dup = self.index.check(case.question, vector)\n        if dup.duplicate:", "        dup = self.index.check(case.question, vector)\n        if False:", (SAFE,)),
    M("dedup-semantic", "testgen/dedup.py", "best >= self._threshold", "best > 1.5", (UNIT, SAFE)),
    M("unans-judge-ignored", "testgen/generator.py", "        if support.sufficient:", "        if False:", (SAFE,)),
    M("leak-filter", "testgen/generator.py", 'problem = question_problem(case.question) or ("question_leaks_answer" if leaks_answer(case.question, case.reference_answer) else None)', "problem = question_problem(case.question)", (SAFE,)),
    M("question-filter", "testgen/generator.py", "problem = question_problem(case.question) or", "problem = None or", (SAFE,)),
    M("resume-skips-decided", "testgen/generator.py", "            if candidate_key(case_type, [row.chunk_id], self.p.prompt_version) in self.decided:\n                continue\n", "", (JOB,)),
    M("stratified-round-robin", "testgen/sampling.py", "layer = [by_doc[d][depth] for d in docs if depth < len(by_doc[d])]", "layer = [by_doc[docs[0]][depth]] if depth < len(by_doc[docs[0]]) else []", (UNIT, JOB)),
    M("document-cap-target-floor", "testgen/sampling.py", "return max(math.ceil(target * max_share), math.ceil(target / documents), 1)", "return max(math.ceil(target * max_share), 1)", (UNIT,)),
    M("doc-cap-enforced", "testgen/store.py", "        if n_doc >= doc_cap:", "        if False:", (SAFE,)),
    # --- the single write transaction
    M("persist-quota", "testgen/store.py", "        if n_type >= quota:", "        if False:", (SAFE,)),
    M("persist-ownership", "testgen/store.py", "        raise OwnershipLost  # rolls back: a stale worker writes nothing", "        pass", (SAFE,)),
    M("persist-frozen", "testgen/store.py", '    if r["frozen_at"] is not None:\n        raise DatasetUnavailable("The dataset is frozen.")', "    pass", (SAFE,)),
    M("persist-synthetic-only", "testgen/store.py", '    if r["kind"] != "synthetic":', "    if False:", (SAFE,)),
    M("persist-source-unchanged", "testgen/store.py", 'if r is None or r["parse_version"] != docs[d].parse_version', "if False and r is None or r[\"parse_version\"] != docs[d].parse_version", (SAFE,)),
    M("persist-duplicate-check", "testgen/store.py", "        if conn.execute(\"SELECT 1 FROM eval_cases WHERE dataset_id = %s AND generation ->> 'questionKey' = %s\", (dataset_id, generation[\"questionKey\"])).fetchone():", "        if False:", (SAFE,)),
    M("cases-stay-pending", "testgen/store.py", "VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s) ON CONFLICT (id) DO NOTHING RETURNING id", "VALUES (%s, %s, %s, %s, %s, %s, 'approved', %s) ON CONFLICT (id) DO NOTHING RETURNING id", (JOB,)),
    M("resume-ignores-attempts", "testgen/store.py", '"SELECT candidate_key, outcome, reason FROM testgen_attempts WHERE dataset_id = %s"', '"SELECT candidate_key, outcome, reason FROM testgen_attempts WHERE dataset_id = %s AND false"', (JOB,)),
    # --- job plumbing and admission
    M("provider-failure-not-retryable", "testgen/errors.py", "    retryable = True\n    __test__ = False\n\n\nclass BudgetExceeded", "    retryable = False\n    __test__ = False\n\n\nclass BudgetExceeded", (SAFE,)),
    M("worker-claims-without-models", "worker/main.py", "    if deps.testgen is not None:", "    if True:", (SAFE,)),
    M("params-unknown-keys", "testgen/params.py", "        if unknown:", "        if False:", (UNIT,)),
    M("params-workspace-claim", "testgen/params.py", "        if claimed is not None and claimed != workspace_id:", "        if False:", (UNIT, SAFE)),
    M("enqueue-viewer-role", "testgen/enqueue.py", "role IN ('owner','admin','member')", "role IN ('owner','admin','member','viewer')", (SAFE,)),
    M("enqueue-golden", "testgen/enqueue.py", 'if row["kind"] != "synthetic" or row["frozen_at"] is not None:', "if False:", (SAFE,)),
    M("prompt-allow-list", "testgen/prompts.py", "if not isinstance(name, str) or name not in NAMES or", "if not isinstance(name, str) or", (UNIT,)),
]


def run(cmd: list[str], env: dict[str, str]) -> int:
    return subprocess.run(cmd, cwd=AI, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true", help="skip the clean-tree check")
    a = ap.parse_args()
    if a.list:
        for m in MUTATIONS:
            print(f"{m.name:34} {m.file}")
        return 0
    chosen = [m for m in MUTATIONS if not a.only or m.name in a.only.split(",")]
    env = {**os.environ, "PYTHONPATH": f"{AI / 'src'}:{AI / 'tests'}"}
    if not (env.get("DATABASE_URL_WORKER") and env.get("DATABASE_URL_OWNER")):
        print("DATABASE_URL_WORKER and DATABASE_URL_OWNER are required", file=sys.stderr)
        return 2
    files = sorted({m.tests for m in chosen})
    for tests in files:  # the suites must be green BEFORE mutating, or "killed" means nothing
        if run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests], env) != 0:
            print(f"baseline failed for {tests}; fix the tests first", file=sys.stderr)
            return 2
    results: list[tuple[str, str]] = []
    for m in chosen:
        path = SRC / m.file
        original = path.read_text(encoding="utf-8")
        if original.count(m.old) != 1:
            results.append((m.name, "NOT-APPLICABLE"))
            print(f"NOT-APPLICABLE {m.name}: pattern found {original.count(m.old)} times")
            continue
        started = time.monotonic()
        try:
            path.write_text(original.replace(m.old, m.new), encoding="utf-8")
            code = run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *m.tests], env)
        finally:
            path.write_text(original, encoding="utf-8")
        status = "KILLED" if code != 0 else "SURVIVED"
        results.append((m.name, status))
        print(f"{status:9} {m.name}  ({time.monotonic() - started:.0f}s)", flush=True)
    killed = sum(s == "KILLED" for _, s in results)
    bad = [n for n, s in results if s != "KILLED"]
    print(f"\n{killed} killed, {len(bad)} not killed, of {len(results)}" + (f": {', '.join(bad)}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
