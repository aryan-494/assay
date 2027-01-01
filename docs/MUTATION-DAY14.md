# Day 14 mutation checks

`python scripts/mutation_day14.py` (flags: `--list`, `--only a,b`). Each mutation makes one minimal change to a production safeguard (removes a check, flips a rule), runs the tests meant to protect it, and expects them to **fail** (KILLED). It first requires the chosen suites to be green, and always restores the file. Requires `DATABASE_URL_WORKER` and `DATABASE_URL_OWNER`; takes about 13 minutes.

## Final run: 50 of 50 killed

History, so the number is not mistaken for a first-try result: the first pass left 4 not killed. `g-unique-in-passage` was an equivalent mutant (the document-wide uniqueness check already covers a repeat inside a passage), so the redundant condition was removed from the code instead of keeping a mutation that cannot fail. `g-single-one-passage` showed a real gap (no test gave single-hop grounding two passages), so a unit test was added. `prompt-allow-list` showed the path-traversal case (`../v1/critic`) was untested; a test was added. `tenant-scope-on-attempts` did not match its pattern and was rewritten as `resume-ignores-attempts`, which is killed. While re-running, an `enqueue-viewer-role` mutation also exposed a test that left a user row behind when the safeguard was broken; its cleanup was hardened.

What these mutations do NOT show: that the tests cover behaviour nobody thought to mutate, or anything about real model quality.

```
KILLED    g-verbatim  (1s)
KILLED    g-unique-in-document  (1s)
KILLED    g-integrity  (1s)
KILLED    g-min-quote  (1s)
KILLED    g-overlap  (1s)
KILLED    g-multi-uses-all-passages  (1s)
KILLED    g-single-one-passage  (1s)
KILLED    p-exact-keys  (1s)
KILLED    p-real-booleans  (1s)
KILLED    p-quote-not-stripped  (1s)
KILLED    p-support-coherent  (1s)
KILLED    c-answerable  (13s)
KILLED    c-evidence-sufficient  (14s)
KILLED    c-ambiguous  (16s)
KILLED    c-leakage  (17s)
KILLED    c-trivial  (18s)
KILLED    c-answer-correct  (17s)
KILLED    c-multi-hop  (1s)
KILLED    c-unans-answerable  (23s)
KILLED    c-unans-on-topic  (23s)
KILLED    repair-unbounded  (1s)
KILLED    ledger-budget  (6s)
KILLED    ledger-counts-previous-attempts  (6s)
KILLED    ledger-records-job  (4s)
KILLED    truncated-accepted  (1s)
KILLED    tx-open-during-model-call  (2s)
KILLED    dedup-exact  (28s)
KILLED    dedup-semantic  (1s)
KILLED    unans-judge-ignored  (20s)
KILLED    leak-filter  (9s)
KILLED    question-filter  (7s)
KILLED    resume-skips-decided  (5s)
KILLED    stratified-round-robin  (1s)
KILLED    document-cap-target-floor  (1s)
KILLED    doc-cap-enforced  (31s)
KILLED    persist-quota  (30s)
KILLED    persist-ownership  (28s)
KILLED    persist-frozen  (29s)
KILLED    persist-synthetic-only  (30s)
KILLED    persist-source-unchanged  (29s)
KILLED    persist-duplicate-check  (32s)
KILLED    cases-stay-pending  (3s)
KILLED    resume-ignores-attempts  (5s)
KILLED    provider-failure-not-retryable  (27s)
KILLED    worker-claims-without-models  (30s)
KILLED    params-unknown-keys  (1s)
KILLED    params-workspace-claim  (1s)
KILLED    enqueue-viewer-role  (31s)
KILLED    enqueue-golden  (32s)
KILLED    prompt-allow-list  (1s)

50 killed, 0 not killed, of 50
```
