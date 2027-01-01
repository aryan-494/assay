# Day 14 (blueprint Day 15): automated test-set generation and critic filtering

Scope: blueprint section 8.2 as restated in the Day 14 request, parts A to G. Human review, dataset freezing and the golden-dataset UI are Day 15 and are **not** built here. Nothing in this change can approve, freeze or promote a case: generated cases are inserted with `review_status = 'pending'` and `reviewed_by = NULL`, into `synthetic` datasets only.

> The original blueprint file was not attached to the Day 14 message, so this implementation follows the Day 14 request and your repository (schema, worker, retrieval, LLM and embedding code). If section 8.2 says something that contradicts `docs/DAY14.md`, the request text won.

## 1. What was built

```
enqueue (CLI)            worker (existing loop, heartbeat, reaper, shutdown)
  dataset + job  ───────▶  claim generate_testset ──▶ TestsetGenerator.run()
  dedupe_key per dataset        │
                                ├─ sample      stratified anchors (round-robin over documents), multi-hop partner = nearest other chunk
                                ├─ generate    model (purpose testgen): question + answer + VERBATIM quotes
                                ├─ ground      quote -> exact span of the parsed document text; fabricated/ambiguous/invalid rejected
                                ├─ filter      deterministic: context-dependent, too short, answer leaked into question
                                ├─ dedup       normalized exact, then semantic (existing embedding provider + embedding_cache)
                                ├─ critic      model (purpose judge): 7 strict booleans, bounded repair, malformed = reject
                                │   unanswerable: retrieval (HybridRetriever) -> support judge -> critic
                                └─ persist     ONE short tx: case + evidence + attempt, under a lock on the dataset row
```

New code is in `apps/ai/src/evalrag_ai/testgen/`: `params` (validated payload), `settings`, `sampling`, `grounding`, `schemas` (strict parsers and decisions), `checks`, `dedup`, `llmcall` (bounded repair loop and the call ledger), `store` (all SQL), `generator` (the loop), `handler`, `enqueue`, `cli`, and versioned prompts in `testgen/prompts/v1/`. Small edits to existing code: `Deps.testgen` field, `worker/main.py` (`handlers_for`, opt-in registration), `ObjectStore.get_bytes_bounded`.

### A. Three categories, stratified sampling
- `single_hop`: one passage (chunk), 1 to 3 quotes, all from that passage.
- `multi_hop`: the anchor chunk plus a partner chosen among the anchor's nearest other chunks by embedding (excluding the chunk itself, its direct neighbours in the same document and near-copies above similarity 0.98). The model must quote **every** passage; the critic must say a single passage is *not* enough.
- `unanswerable`: a plausible question about the anchor's subject that the model was told the passage does not answer; validated by section E.
- Sampling is round-robin over documents (random document order, random chunk order per document, seeded), so no document dominates. On top of that an accepted-case cap per anchor document (`maxDocShare`, default 25%, never below what is needed to reach the target) is enforced **inside the write transaction**.

### B. Ground truth and evidence
The model never supplies offsets. It supplies a quote and the passage number; the server computes the span and accepts it only if all hold: the quote is verbatim in the passage (exact characters, no normalisation), it occurs exactly once in the whole parsed document (else `evidence_ambiguous`), it is at least 25 characters, the span is a real slice of the parsed text, spans do not overlap, the chunk text equals the parsed text at its recorded offsets (detects a parse/index disagreement: `source_mismatch`), and the passage-count rule for the type holds. Spans are stored in `eval_case_evidence` as code-point offsets into the document's parsed text with `parse_version`, independent of chunk boundaries. At write time the source documents are re-checked (alive, same parse version, same parsed-text key and SHA-256), else the candidate is rejected as `source_changed`.

### C. Critic
One call with seven booleans plus a bounded `reason`: `answerable`, `evidence_sufficient`, `ambiguous`, `answer_leakage`, `trivial`, `answer_correct`, `single_passage_sufficient`. Parsing is the repo's strict JSON grammar plus an exact key set and real booleans only (`"true"`, `1`, `null` are rejected). A candidate is approved only when every required field is present and every value is favourable. A malformed response triggers at most `repairAttempts` (default 1, max 2) repair calls that carry only the error **category**; after that the candidate is rejected as `malformed_critic`. There is no code path from a model failure to an approval. The critic model is separately configurable (`TESTGEN_CRITIC_MODEL`) so it can differ from the generator.

### D. De-duplication
Normalized exact match (`question_key`, the repo's `normalize_query`), then cosine similarity against accepted questions using the configured embedding provider, cached in `embedding_cache` (keyed by workspace, model key and the hash of the normalized question). The threshold is a parameter (`dedup.semanticThreshold`, `null` disables). **The default 0.90 is an uncalibrated starting point**: it was only exercised with a lexical test embedder. Every accepted case stores its nearest-neighbour similarity (`generation.dedup.nearestSimilarity`), and `python -m evalrag_ai.testgen.cli dedup-report` prints the nearest-neighbour histogram and the most similar pairs so you can choose a threshold from your own data. A unique index `(dataset_id, generation->>'questionKey')` makes exact duplicates impossible even under concurrent generators.

### E. Unanswerable validation
Retrieval is used to find the best candidate evidence (same retriever as chat: `HybridRetriever`, mode and `topK` configurable); the topic passage is always added to what the judge sees. A support judge then decides, from the passages, whether the question can be answered (`sufficient` must be false and `supporting` empty; incoherent combinations are malformed). A second critic call checks plausibility, ambiguity and triviality. **Retrieval scores are recorded for information only and never decide anything**: the test `test_low_retrieval_scores_alone_do_not_prove_unanswerability` pins this.

### F. Persistence, job, reliability
- **Schema**: migration `0003_testset_generation.sql` (additive): `eval_cases.generation jsonb` (provenance), a partial unique index on the question key, and table `testgen_attempts` (one row per decided candidate, forced RLS). Everything else reuses existing tables: `eval_datasets` (kind `synthetic`), `eval_cases`, `eval_case_evidence`, `jobs`, `llm_calls` (`job_id`, purposes `testgen`/`judge`, both already allowed). Drizzle schema updated; `db:check` reports 31 tables, 314 columns.
- **Job**: type `generate_testset`, claimed by the existing worker loop, heartbeat, reaper and shutdown logic, unchanged. Opt-in: a worker only claims it when `TESTGEN_ENABLED=true` and models are configured; otherwise the job stays queued.
- **Idempotency**: `enqueue` creates or reuses the synthetic dataset and the job with `dedupe_key = generate_testset:<datasetId>` (unique while queued/running): enqueueing twice returns the same job. Candidate keys and case ids are deterministic (`uuid5(dataset, candidateKey)`), decided candidates are in `testgen_attempts`.
- **Crash recovery / retry / resume**: a retry, a reaped stale job, or a new job for the same dataset reads accepted cases and decided candidates and continues; it never regenerates a decided candidate and never exceeds the target. Call budget counts `llm_calls` rows of the job across attempts.
- **Retry classification**: provider outage on a candidate skips it without deciding it; 5 consecutive outages (configurable) raise a retryable error and requeue the job with backoff, keeping progress. Malformed/blocked/bad model output rejects that candidate only. Storage/embedding errors use the existing `retryable` flag. Invalid payload, missing/frozen/golden dataset, unknown recipe, recipe/embedder mismatch, missing corpus fail permanently.
- **No transaction across external calls**: database operations use short tenant transactions; reservation and candidate persistence may execute multiple SQL statements atomically. No model, embedding or storage invocation holds those locks. A test asserts, at every model call, that no worker-role session is `idle in transaction`/`active`.
- **Tenant safety**: the worker sets `app.workspace_id` for every transaction (forced RLS); the payload's workspace must equal the job's; dataset, recipe, chunks and documents are read under RLS, so another tenant's id simply does not exist. Tests include jobs naming another tenant's dataset/recipe.
- **Write-time re-checks (under `FOR UPDATE` on the dataset and job rows)**: both accepted and rejected candidate writes require current ownership and an unfrozen synthetic dataset. Accepted cases additionally re-check source documents, type and document quotas, and exact duplicates. A stale worker cannot write candidate decisions; it may still record usage for a previously reserved call.
- **Accounting**: reserve one durable `llm_calls` row before each provider invocation, including repairs, under the currently owned job row lock. Reported token usage and latency update that reservation. Failed, interrupted, or never-started reserved calls still consume the budget; zero tokens and NULL latency denote unknown usage, not free calls. Cost remains unpriced (`cost_usd = 0, price_known = false`). Embedding calls are counted in the job summary only. This bounds logical invocations, not provider-internal retries or monetary spend.
- **Bounds**: `maxRuntimeSeconds` is a per-worker-run deadline, checked before model reservations; model deadlines are clipped to it. It is not a strict end-to-end wall-clock limit for database, storage or embedding operations. `maxCandidates` (default 4 x target), `maxLlmCalls` (default 12 x target, cap 20000), `maxRuntimeSeconds` (default 4 h), per-call token and time limits, bounded repair, LRU of 6 parsed documents in memory, at most 200,000 chunk rows considered. The loop is sequential by design.
- **Summary**: a run that ends on a budget is a normal, partial `succeeded` job; `jobs.last_error` carries a one-line summary (`summary: 143/200 cases (...); stop=model_call_budget; ...`). Enqueue again with the same dataset name to continue.

### G. Completion criteria
The pipeline targets 200 candidates by default. **No real 200-case dataset was produced in this work** (no live model access here). Section 6 is the procedure to produce it.

## 2. Key decisions and trade-offs
| Decision | Why | Cost |
|---|---|---|
| Quotes must be verbatim and unique in the document | Unambiguous, checkable ground truth | Passages with repeated boilerplate, tables or OCR noise yield more rejections |
| Evidence spans computed by the server | The model cannot fabricate offsets | A model that paraphrases is rejected, not repaired |
| Cheap deterministic filters and dedup before the critic | Saves calls | Filters are heuristics; see limitations |
| Critic fail-closed, strict booleans | A malformed answer can never approve | Some good candidates are lost to format noise (bounded by one repair) |
| Attempts table instead of re-deriving | Resume without re-spending; honest rejection statistics | One extra table |
| Anchor-document cap, not partner-document cap | Simple, enforceable in SQL | A multi-hop partner document is not counted |
| Opt-in worker registration | Generation spends money | One more env flag |
| No API route yet | Not requested; review UI is Day 15 | Enqueue is by CLI/SQL for now |

## 3. Security notes
Document text reaches the model only inside the JSON `user` message, never in the system prompt, and every prompt states that passages are untrusted data. Model output is validated with a narrow grammar and is never executed or echoed back (repair prompts carry an error category only). `generation.critic.reason` is model-authored text (max 200 chars, control characters rejected): **the Day 15 review UI must render it as plain text**. Logs contain counts, ids and reason categories, never passages, prompts, questions or model output. The CLI prints no secrets. `jobs.last_error` summaries contain counts and reason categories only.

## 4. Configuration
Worker: `TESTGEN_ENABLED`, `TESTGEN_MODEL`, `TESTGEN_CRITIC_MODEL`, `TESTGEN_TEMPERATURE`, `TESTGEN_MAX_OUTPUT_TOKENS`, `TESTGEN_CRITIC_MAX_OUTPUT_TOKENS`, `TESTGEN_CALL_DEADLINE_SECONDS`, `TESTGEN_MAX_CONSECUTIVE_PROVIDER_FAILURES` (see `.env.example`); plus the existing `GEMINI_API_KEY`, `LLM_MODEL`, `JUDGE_MODEL`, `EMBEDDING_*`.

Job parameters (payload, all optional except the ids; unknown keys are rejected): `target` (1 to 1000, default 200), `mix` (`{single_hop: .5, multi_hop: .3, unanswerable: .2}`, must sum to 1), `seed`, `maxDocShare`, `minPassageChars` (300), `maxPassageChars` (3000), `maxCandidates`, `maxLlmCalls`, `maxRuntimeSeconds`, `repairAttempts`, `neighbors`, `promptVersion`, `dedup.semanticThreshold`, `retrieval.mode|topK`.

## 5. Verification (what was actually executed)
Environment: Linux sandbox, PostgreSQL 16 + pgvector, moto S3, the scripted `PolicyLLM` and the lexical `HashingEmbeddings`. **No live Gemini, no real embedding model.**

| Check | Result |
|---|---|
| Python baseline on your Day 13 tree, before edits | 1,207 passed |
| Python after Day 14 | **1,457 passed**, 4 deselected (+250 new: 176 unit, 8 job, 64 safety, 2 CLI) |
| Chaos (`-m chaos`) | 4 passed |
| API regression | 356 passed, 8 skipped (opt-in), `tsc --noEmit` clean |
| `db:check` (Drizzle vs database, migration 0003 applied) | 31 tables, 314 columns match |
| Mutation checks (`scripts/mutation_day14.py`) | see `docs/MUTATION-DAY14.md` |
| Web tests, `next build`, Chromium E2E, `db/tests` (Docker) | not re-run; no web or Docker change was made |

What the integration tests exercise for real: ingestion, chunking, embeddings, pgvector neighbour search, hybrid retrieval, the worker loop with heartbeat, RLS with forced policies, the reaper. What is scripted: the model responses (good by default; per test, malformed, hostile, fabricated or failing).

Covered by tests: all three types persisted as pending; exact spans re-read from object storage; stratification and the document cap; fabricated, altered, too-short, overlapping, ambiguous and wrong-passage evidence; malformed generator JSON (extra/missing keys, bad types); malformed critic JSON (9 variants) never approving and bounded repair; every critic dimension rejecting; multi-hop needing every passage; unanswerable accepted only after retrieval + judge, judge-says-answerable rejected, incoherent judge output rejected; exact and semantic duplicates, threshold decides, disabled mode; blocked/bad/unavailable provider responses; persistent outage retries the job and keeps progress, then completes; job stolen mid-run (stale worker writes nothing) then reaped and resumed; dataset frozen mid-run; documents deleted mid-run; budgets exact; resume without regenerating decided candidates; idempotent enqueue; viewer/non-member/golden/frozen refusal; cross-tenant dataset, recipe and workspace claims; RLS with no tenant context; workers without models do not claim the job; single write transaction limits; no open transaction during model calls.

## 6. Procedures

### Opt-in live acceptance (small, capped, spends real calls)
```
export ASSAY_LIVE_GEMINI=1 TESTGEN_ENABLED=true        # plus the normal worker env: DATABASE_URL_WORKER, S3_*, EMBEDDING_*, GEMINI_API_KEY, LLM_MODEL
python apps/ai/tests/manual/testgen_live.py --workspace <ws> --user <user> --index-config <cfg> --target 6
```
It enqueues a 6-case job with a hard call cap (`max(30, 10 x target)`), runs one worker pass, and prints job status, rejection counts and the cases with their critic verdicts. Read them: are questions natural, answers right, multi-hop truly two-passage, unanswerable truly unanswerable? Nothing is approved.

### Producing the real 200-case candidate dataset
1. Ingest the corpus (status `ready` for the recipe you will evaluate).  2. Run the live acceptance above; fix configuration if the rejection mix is dominated by one reason (for example `evidence_ambiguous` means repetitive boilerplate; `malformed_critic` means the critic model or prompt needs attention).  3. Start a worker with `TESTGEN_ENABLED=true`:
```
python -m evalrag_ai.worker.main
python -m evalrag_ai.testgen.cli enqueue --workspace <ws> --user <user> --index-config <cfg> --name candidates-v1 --target 200 --params-json '{"maxLlmCalls": 3000}'
python -m evalrag_ai.testgen.cli status  --workspace <ws> --name candidates-v1
```
4. If `status` shows a partial run (`stop=model_call_budget|runtime_budget|candidates_exhausted`), enqueue the same name again; it resumes. `candidates_exhausted` with few cases means the corpus is too small or too repetitive for 200 distinct cases; do not loosen checks to force the number.  5. Run `dedup-report`, inspect the most similar pairs, and re-run with a threshold you chose from the data if needed.  6. Hand the dataset to Day 15 review. Report the real count you got.

## 7. Known limitations and unverified assumptions
- Quality of the critic and the support judge against human judgement is unmeasured. A judge false negative can let an answerable question through as unanswerable; human review (Day 15) is the backstop, and every verdict is stored for audit.
- The 0.90 semantic threshold and the 0.98 partner near-copy cut-off are untested with a real embedding model; the 0.98 cut-off has no dedicated test.
- The document cap counts the anchor document only. Shared boilerplate across documents is treated as distinct documents.
- Candidate keys use chunk ids; re-chunking a document produces new candidates (old accepted cases keep their spans).
- Sequential execution: throughput is bounded by model latency; real timing is unmeasured.
- Crash recovery is tested by simulated ownership loss plus the real reaper, not by killing a real process mid-run (the Day 6 chaos harness covers process kill for ingestion).
- A failed provider call that returns no usage data is not recorded in `llm_calls`; costs are unpriced (`cost_usd = 0`), as elsewhere.
- No HTTP endpoint or UI to start a job; enqueue is by CLI or SQL. `generate_testset` jobs cannot be cancelled by users yet (set the job `canceled`; the worker stops at its next checkpoint).
- Sampling loads at most 200,000 chunk rows and parsed texts up to 40 MB each.

## Local post-hardening verification

- Focused Day 14 tests: 256 passed.
- Python regression: 1463 passed.
- Worker chaos: 4 passed.
- API regression: 356 passed, 8 opt-in skipped.
- API and web TypeScript checks: passed.
- Mutation testing: 50 killed, zero survivors.
- Database schema: 31 tables, 314 columns.

Live Gemini generation, real embedding validation, and
the 200-case candidate dataset remain unverified.
