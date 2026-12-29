# Assay

**A multi-tenant retrieval-augmented generation (RAG) platform for tracing answers back to their evidence.**

Assay ingests workspace documents, compares retrieval strategies, and generates answers with passage-level citations. In verification mode, it checks each claim against the cited text before releasing the answer. If the evidence falls short, Assay can revise the draft within a fixed budget or refuse the question.

[Architecture](#architecture) · [Quick start](#quick-start) · [Retrieval](#retrieval-and-ranking) · [Verification](#answer-verification) · [Evaluation](#evaluation) · [Tests](#testing) · [Operations](#operations)

> **Current scope** · The TypeScript API handles authentication, workspaces and document uploads. The Python worker indexes documents. Retrieval, generation and evaluation are available through Python and the CLI. A browser chat interface and authenticated HTTP answer streaming are planned.

## One question, three checks

**What is the refund policy?**

> Customers may return a purchase within thirty days for a full refund [1]. Refund requests are handled by the billing team [1].

**[1]** `refunds.txt` · controlled test workspace · [live acceptance test](apps/ai/tests/manual/verify_real_gemini.py)

| Question | How Assay answers it |
| --- | --- |
| Did search find the right document? | Compare ranked results against known document labels using Hit@k and mean reciprocal rank. |
| Does the citation point to evidence the model saw? | Resolve the marker against the exact context sent to the generator. Recheck the chunk, workspace, index configuration and document state in PostgreSQL. |
| Does that evidence support the claim? | In verification mode, a judge evaluates the claim against its cited passages. Server-side checks can reject the judge's approval. |

The distinction matters. A model could cite the correct refund policy and still promise a **90-day** return window. The citation would resolve, but the unsupported number would give Assay a reason to withhold the draft.

## Architecture

```mermaid
flowchart LR
    subgraph Write["Document ingestion"]
        Client["Authenticated client"] --> API["TypeScript / Express"]
        API -->|Store original| Store[("SeaweedFS / S3")]
        API -->|Enqueue job| DB[("PostgreSQL + pgvector")]
        DB -->|Claim job| Worker["Python worker"]
        Store -->|Read and validate| Worker
        Worker -->|Chunks and vectors| DB
    end
    subgraph Read["Question answering"]
        CLI["Trusted operator / CLI"] --> Run["Python or LangGraph"]
        Run --> Search["Retrieval and optional reranking"]
        Search -->|Workspace-scoped queries| DB
        Run -->|Run, calls and steps| DB
        Run <-->|Generation and optional judging| Gemini["Gemini"]
    end
```

PostgreSQL connects the two paths. The API can accept a document before parsing or embedding finishes. The answer pipeline can then query the indexed corpus without downloading the original file for each question.

| Component | Responsibility | Design trade-off |
| --- | --- | --- |
| [TypeScript API](apps/api/) | Authentication, workspace permissions, audit events, uploads and job creation | Keeps user-facing authorization in one service. The CLI remains a trusted operator tool. |
| [Python worker](apps/ai/src/evalrag_ai/worker/) | Claim, process, retry and recover ingestion jobs | A database queue keeps job state close to the data it controls. Queue traffic shares database capacity with search. |
| [PostgreSQL schema](apps/api/src/db/migrations/) | Tenant isolation, document metadata, chunks, vectors, jobs and execution records | One transaction can commit related changes. Index maintenance and connection limits need monitoring as load grows. |
| SeaweedFS | S3-compatible storage for original files | Keeps large binaries out of relational rows. Storage and database writes have separate failure boundaries. |
| [Retrieval](apps/ai/src/evalrag_ai/retrieval/) | Keyword and vector search, rank fusion, optional cross-encoder scoring | Each stage can be measured separately. A wider candidate pool costs more CPU time. |
| [Answer pipeline](apps/ai/src/evalrag_ai/agent/) | Context selection, citations, routing, generation and verification | Plain Python and LangGraph share node logic and [routing rules](apps/ai/src/evalrag_ai/agent/flow.py). Graph dependencies are optional. |

### Workspace isolation

- **Identity and authorization.** The API uses Argon2id password hashing, JWT access tokens, rotating refresh tokens and workspace roles for owners, admins, members and viewers.
- **Database boundary.** Separate owner, application and worker roles limit privileges. Tenant-scoped transactions set the workspace locally. PostgreSQL enforces row-level security on tenant tables, with explicit workspace filters in application queries.
- **Evidence boundary.** A workspace can have multiple index configurations. The selected configuration determines which chunks and embeddings are eligible. Evidence checks reject missing, altered, deleted, cross-workspace and wrong-configuration chunks.
- **Provider boundary.** External models receive task inputs that can include questions and document text. Use a provider approved for the workspace's data. Prompt delimiters and untrusted-context instructions reduce exposure to document instructions, but cannot guarantee immunity to prompt injection.

> [!WARNING]
> A workspace UUID selects a scope. It does not prove membership. Keep worker credentials and the CLI restricted to trusted operators. An HTTP client must go through an authenticated authorization layer.

### From upload to searchable chunks

1. The API validates and streams the upload to S3-compatible storage, handles duplicate documents and queues indexing work.
2. Workers claim jobs using `FOR UPDATE SKIP LOCKED`. Concurrent workers can claim different jobs while a heartbeat tracks ownership.
3. The worker checks the object digest, extracts PDF, DOCX, Markdown or plain text, normalizes the text and splits it recursively. Character offsets use Python Unicode code points.
4. The embedding provider must match the index configuration. The worker reuses cached embeddings where possible and validates vector dimensions before writing.
5. Chunk upserts, removal of stale vectors, corpus version updates and the successful job transition are committed together. A worker that has lost ownership cannot finalize the job.

**Recovery model.** Work can run more than once. Idempotent writes protect the persisted result. Transient failures use exponential backoff with jitter, permanent input errors stop retrying, and a reaper recovers abandoned jobs. On shutdown, workers get a grace period to finish or release work.

## Quick start

Choose the path that matches your environment. **The first path runs without PostgreSQL, a model download or a Gemini key.** The remaining examples assume a configured development workspace.

### 1. Run the core checks

Use Bash on Linux or WSL, Git and Python 3.12+ with a recent pip supporting dependency groups. Local acceptance used Python 3.14.4.

```bash
git clone https://github.com/aryan-494/assay.git
cd assay/apps/ai

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e . --group dev

.venv/bin/python -m pytest -q \
  tests/unit/test_agentic_structured.py \
  tests/unit/test_agentic_flow.py \
  tests/unit/test_verification.py

.venv/bin/python -m evalrag_ai.agent.cli ask --help
```

### 2. Prepare a development workspace

For the complete stack, use Docker Compose, Node.js and pnpm. The development environment used Node.js 26, pnpm 10, PostgreSQL 16 with pgvector, and SeaweedFS. Follow the version declarations in the checkout.

From the repository root in a new shell, inspect the available scripts and start the backing services.

```bash
pnpm install --frozen-lockfile
pnpm --dir apps/api run
docker compose up -d --wait postgres seaweedfs
docker compose ps
```

Before running the API or integration tests, complete these steps once per development database.

1. Configure local credentials and storage settings using the repository's environment templates and [Compose configuration](compose.yaml). Keep secrets outside Git.
2. Check the [database initialization scripts](db/init/) for roles and extensions. Apply the [versioned migrations](apps/api/src/db/migrations/) through the API's migration script listed above. The [integration workflow](.github/workflows/ai-integration.yml) shows the database bootstrap sequence.
3. Configure `DATABASE_URL_WORKER` for the Python service. Integration fixtures also require `DATABASE_URL_OWNER` for test setup. Use a disposable test database and keep owner privileges out of the running application.
4. Configure the S3 bucket and an embedding provider compatible with the workspace's index. Start the API with its development script, then run `docker compose up -d worker` from the repository root.
5. Authenticate, create or choose a workspace, upload a supported document and wait for its status to become `ready`. For the example below, use a text file containing your refund policy.

The reference development ports are `4000` for the API, `15432` for PostgreSQL and `8333` for S3. Check `docker compose ps` for local overrides.

### 3. Inspect retrieval before calling a model

From `apps/ai`, set the UUID of an authorized workspace. Full-text search works without a query embedding provider.

```bash
read -rp "Workspace UUID: " WORKSPACE_ID
export WORKSPACE_ID

.venv/bin/python -m evalrag_ai.retrieval.rerank_cli search \
  --workspace "$WORKSPACE_ID" --mode fts -k 3 \
  "What is the refund policy?"
```

Check the filenames and excerpts. If the relevant passage is absent, inspect the workspace, document status and selected index configuration before changing the generation prompt.

### 4. Ask a verified question

This example sends the question and selected evidence to Gemini. Calls can consume quota or incur charges. Choose a model with generation access for your account.

```bash
read -rsp "Gemini API key: " GEMINI_API_KEY
echo
export GEMINI_API_KEY
export LLM_MODEL=gemini-3.1-flash-lite

.venv/bin/python -m evalrag_ai.agent.cli ask \
  --workspace "$WORKSPACE_ID" --mode fts \
  --agentic --verify --json \
  "What is the refund policy?"

unset GEMINI_API_KEY
```

Read `refused`, `refusal_reason`, `grounded` and `citations` together. A completed run may legitimately refuse. Use `run_id` to correlate the result with its recorded steps and model calls.

<details>
<summary><strong>Optional installation · LangGraph and local cross-encoder</strong></summary>

From `apps/ai`, keep optional dependencies in a separate environment so the base installation stays lightweight.

```bash
python3 -m venv .venv-optional
.venv-optional/bin/python -m pip install --upgrade pip
.venv-optional/bin/python -m pip install -e '.[agent,rerank]' --group dev
.venv-optional/bin/python -m pip check
```

Use the optional interpreter to run `ask --graph` or `ask --rerank` with the workspace and question arguments above. Install only `.[agent]` or `.[rerank]` if you need one feature. PyTorch can be a large install. See the [CPU setup and offline guide](docs/RERANKING.md) before choosing a wheel.

</details>

## Retrieval and ranking

A support engineer might search for `E-4417` or ask *Why did the payment gateway time out?* The first query contains a rare identifier. The second expresses the same problem in ordinary language. Assay supports both search strategies and can combine their rankings.

| Mode | Mechanism | Best starting point |
| --- | --- | --- |
| `fts` | PostgreSQL full-text search over indexed `tsvector` values using a GIN index | Error codes, product names and distinctive terms |
| `vector` | Cosine distance over 768-dimensional pgvector embeddings | Paraphrases and related concepts with a semantic embedding provider |
| `hybrid` | Reciprocal Rank Fusion (RRF) over lexical and vector candidate lists | Mixed queries where either signal might miss the relevant passage |

**Exact versus approximate search.** The default vector strategy uses exact search for scopes of up to 10,000 vectors. Larger scopes can use HNSW with candidate overfetching and adaptive search breadth. If filtering leaves too few results, exact search can fill the gap. Returning enough rows alone does not establish recall, so the [recall tool](apps/ai/scripts/recall_check.py) compares approximate results with exact neighbors.

**Why fuse ranks?** A cosine score and a PostgreSQL text rank have different scales. [RRF](apps/ai/src/evalrag_ai/retrieval/fusion.py) uses positions instead. With equal weights and the default constant of 60, a passage ranked second in both lists scores `2 / 62 ≈ 0.0323`. A passage ranked first in just one scores `1 / 61 ≈ 0.0164`. Agreement can outweigh a single high rank.

**Why rerank before truncation?** A cross-encoder scores the query and passage together. If the best passage starts at rank nine, reranking only the top three cannot recover it. Assay scores a wider pool first, then takes the final top-k. The default pool is 50, capped at 200. Ties preserve input order. Invalid scores and model failures raise errors.

The optional model is [MS MARCO MiniLM L-6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2). Its scoring runs outside the retrieval transaction. Use a pinned revision for repeatable runs and cache the model before selecting offline mode.

## Answer verification

The CLI exposes three levels of processing. Add `--graph` to use LangGraph as the execution driver. The same decision table also drives the plain Python implementation.

| Flags | Work performed | What the caller sees |
| --- | --- | --- |
| Default | Retrieve, prepare context, generate with citation markers and finalize | Provisional tokens followed by a final result or error |
| `--agentic` | Classify intent, rewrite queries, retrieve, grade relevance and retry within limits | Step events and provisional generation tokens |
| `--agentic --verify` | Add claim verification and bounded regeneration | Step events, then a final result or error. Draft tokens stay private. |

`--verify` requires `--agentic`. With `--json`, the CLI emits only the authoritative result on success. A streaming consumer must discard provisional text on failure and replace it if the final result is a refusal.

```mermaid
flowchart TD
    A["Classify question"] -->|In scope| B["Rewrite search queries"]
    A -->|Chitchat or unsafe| Z["Canned reply or refusal"]
    B --> C["Retrieve and check evidence"]
    C --> D["Grade against original question"]
    D -->|Too few results and retry available| B
    D -->|No relevant evidence after retries| R["Refuse"]
    D -->|Relevant evidence| E["Generate buffered draft"]
    E --> F["Validate markers and split claims"]
    F -->|Checkable| G["Judge claims against cited passages"]
    F -->|No usable answer| R
    F -->|Invalid citations| H{"Revision allowed?"}
    G --> I["Apply server checks"]
    I -->|Unsupported| H
    H -->|Budget available| E
    H -->|Exhausted| R
    I -->|Supported| J["Recheck evidence"]
    J --> K["Persist and publish answer"]
```

### How a draft earns a citation

1. **Search preserves intent.** The first retrieval round searches the original question before rewrites. Grading and generation use the original question. Rewrites broaden retrieval without silently replacing the user's request.
2. **Context fixes the citation namespace.** Length limits shape the final context. Only passages actually supplied to the model can be referenced by markers such as `[1]`. The streaming parser handles markers split across provider chunks.
3. **The judge checks individual claims.** Server-defined units receive one structured verdict each. Missing IDs, duplicates, unexpected fields and unknown verdicts invalidate the response. A bounded repair attempt counts toward the call budget.
4. **Server rules can override approval.** Citation bounds, number consistency, lexical overlap and restricted non-factual framing provide independent checks. A failed check can downgrade a verdict. It cannot turn a rejected claim into a supported one.
5. **Revision uses the same evidence.** The generator receives structured feedback and a chance to revise. Every revised answer goes through verification again. The pipeline rechecks evidence after judging and before publication.

| Stored `grounded` | Meaning |
| --- | --- |
| `true` | The draft passed the configured judge and server checks. |
| `false` | The draft was rejected as unsupported and the run refused it. |
| `NULL` | No verification decision was recorded, for example when verification was disabled, evidence was absent or the run failed. |

> [!IMPORTANT]
> Grounding measures agreement with supplied evidence. An outdated source can support an incorrect answer. A judge can miss subtle contradictions, and English-centric checks can reject valid paraphrases. The live example used the same model for generation and judging.

### Budgets and configuration

| Setting | Reference value | Effect |
| --- | --- | --- |
| `LLM_MODEL` | Required for generation | Selects the generation model |
| `AGENT_UTILITY_MODEL` | Falls back to generation model | Classifies, rewrites and grades |
| `JUDGE_MODEL` | Falls back to utility model | Checks claim support |
| `AGENT_MAX_RETRIEVAL_RETRIES` | 2 | Allows up to two retries after the initial search round |
| `AGENT_MIN_RELEVANT` | 1 | Determines when to seek more evidence |
| `AGENT_MAX_LLM_CALLS` | 12 | Caps logical calls across the run, including structured-output repairs |
| `VERIFY_MAX_REGENERATIONS` | 1, allowed range 0–2 | Limits revisions after the first draft |
| `ANSWER_DEADLINE_SECONDS` | 120 in the live verification run | Limits overall elapsed time across stages |

A typical verified answer uses five logical calls — classify, rewrite, grade, generate and verify. Regeneration needs room for another generation and verification pair. A retrieval retry seeks better evidence, a repair corrects malformed model output, and regeneration revises an unsupported draft. Each solves a different failure.

## Evaluation

### A paired retrieval experiment

The [reranking benchmark](apps/ai/scripts/rerank_check.py) compares a baseline and a reranked result from the **same candidate pool** for each question. This controls for variation between separate retrieval calls. It records quality and latency separately, including cold model initialization.

From `apps/ai`, adapt the [example cases](docs/hybrid_cases.example.json) to match documents in your workspace. Prefer document UUIDs when filenames are ambiguous.

```bash
.venv-optional/bin/python scripts/rerank_check.py \
  --workspace "$WORKSPACE_ID" \
  --cases ../../docs/hybrid_cases.example.json \
  --mode hybrid --pool 50 -k 3 --json
```

Hybrid mode needs a compatible embedding provider. The first reranking run may download model weights. For retrieval-only comparisons, see [hybrid_check.py](apps/ai/scripts/hybrid_check.py).

| Five-question local experiment | Hybrid baseline | With cross-encoder |
| --- | ---: | ---: |
| Hit@1 | 4/5 | 5/5 |
| Hit@3 | 5/5 | 5/5 |
| MRR@3 | 0.900 | 1.000 |
| Mean end-to-end latency | 47.60 ms | 3,579.55 ms |

**What changed?** One relevant document moved from second to first. Both arms already returned a relevant document in the top three for every question. Hit@k counts questions with a relevant result among the first k, while MRR@k averages the reciprocal of the first relevant rank, assigning zero to misses.

**Conditions matter.** This run used a real CPU cross-encoder, simulated vector embeddings and a small controlled corpus. The reranked mean includes 14.51 seconds of one-time initialization across five questions. Mean scoring time was 630.52 ms. Ties can change the baseline ordering. Use representative labels, repeated runs and separate cold and warm measurements before choosing a deployment configuration.

## Testing

The following results are a snapshot of the merged verification milestone. The optional suites run separately from default test discovery.

| Suite | Observed result | Coverage |
| --- | ---: | --- |
| Python regular suite | 1,207 passed | Unit tests, PostgreSQL integration, retrieval, generation and verification |
| Worker chaos suite | 4 passed | Random worker termination, graceful shutdown and job recovery |
| Optional LangGraph suite | 43 passed | Driver parity, cancellation, backpressure, accounting and tracing controls |
| Live Gemini acceptance | 3 scenarios passed across two runs | Python and LangGraph refund answers plus refusal on an unrelated question |

The first live Python attempt timed out. Its isolated rerun passed. Both successful refund runs used `gemini-3.1-flash-lite` and required zero regenerations. These scenarios exercise the integration. They do not estimate production accuracy or availability.

### Reproduce the test groups

Use a configured test database. Stop the Compose worker so it cannot claim jobs owned by test fixtures. Run from the repository root.

```bash
docker compose up -d --wait postgres seaweedfs
docker compose stop worker
cd apps/ai

.venv/bin/python -m pytest -q -m "not chaos" -rs --tb=short
.venv/bin/python -m pytest tests/chaos -m chaos -v --tb=short

.venv-optional/bin/python -m pytest \
  tests/manual/agent_graph.py \
  tests/manual/agentic_graph.py \
  tests/manual/verify_graph.py -q -rs --tb=short
```

Inspect skipped tests. Missing database settings or optional dependencies can reduce coverage. Restart the worker with `docker compose up -d worker` from the root when you return to ingestion.

<details>
<summary><strong>Opt-in live Gemini acceptance</strong></summary>

Run from `apps/ai` with test fixtures configured and the Compose worker stopped. The subshell keeps credentials local to this invocation.

```bash
(
  read -rsp "Gemini API key: " GEMINI_API_KEY
  echo
  export GEMINI_API_KEY
  export LLM_MODEL=gemini-3.1-flash-lite
  export JUDGE_MODEL="$LLM_MODEL"
  export LLM_MAX_ATTEMPTS=1 LLM_MAX_OUTPUT_TOKENS=256
  export LLM_TEMPERATURE=0 ANSWER_DEADLINE_SECONDS=120
  export AGENT_MAX_LLM_CALLS=12 VERIFY_MAX_REGENERATIONS=1
  ASSAY_REAL_GEMINI_CHECK=1 .venv-optional/bin/python -m pytest \
    tests/manual/verify_real_gemini.py -v -s --tb=short
)
```

This test transmits fixture data to Gemini and may incur charges. Keep provider credentials out of source control, logs and issue reports.

</details>

## Operations

### Follow a run through PostgreSQL

| Record | What it tells you | Persistence boundary |
| --- | --- | --- |
| `query_runs` | Workspace, configuration, status, latency, retries, regenerations, grounding and token totals | Created before retrieval. Finalized in a short transaction with call records. |
| `llm_calls` | Ordered logical calls, model, purpose, latency and token counts | Includes repairs and repeated generation attempts. Unknown usage is flagged. |
| `run_steps` | Completed node, sequence, duration, status and approved metadata | Best-effort writes after each node. Completed steps can survive a later failure. |

External model calls run outside database transactions. This keeps locks and transaction snapshots short. Evidence is checked again because a document can change while a model is working. These checks narrow the race window without providing a single atomic snapshot across external calls.

Step metadata excludes free-form prompts, passages and drafts. Run records can contain questions and final answers, so apply access controls and retention policies to the database and its backups. A recorded zero cost with `price_known=false` means pricing is unavailable.

### Failure guide

| Symptom | What to inspect |
| --- | --- |
| Document stays queued | Check worker status, storage access and job ownership. Run `.venv/bin/python -m evalrag_ai.worker.admin status` from `apps/ai`. |
| Search misses the expected source | Confirm workspace, recipe, document readiness and embedding compatibility. Compare FTS and vector results separately. |
| No text appears during verification | This is expected. Follow step events until the terminal result. |
| `evidence_integrity` | The selected evidence failed a database check. Inspect deletion, reindexing or workspace and recipe mismatches. |
| `llm_timeout` | Discard provisional output. Check the last completed step, provider latency and remaining deadline before retrying. |
| Duplicate request ID | Inspect the original run in its workspace. Duplicate starts are rejected and do not replay the original response. |
| Run remains `running` after process death | Inspect persisted steps and confirm the process is gone. Ingestion has stale-job recovery. Answer runs still need reconciliation after a hard kill. |

## Code and documentation

| Start here | Continue with |
| --- | --- |
| [API source](apps/api/src/) · [Migrations](apps/api/src/db/migrations/) | Identity, permissions, schema and workspace boundaries |
| [Ingestion](apps/ai/src/evalrag_ai/ingestion/) · [Worker](apps/ai/src/evalrag_ai/worker/) | Parsing, chunking, job ownership and recovery |
| [Hybrid retrieval](docs/DAY8.md) · [Reranking](docs/DAY9.md) · [CPU runbook](docs/RERANKING.md) | Candidate selection, paired evaluation and offline models |
| [Cited generation](docs/DAY10.md) · [Generation runbook](docs/GENERATION.md) | Provider configuration, CLI and streaming contract |
| [Agentic retrieval](docs/DAY11.md) · [Verification](docs/DAY12.md) | Routing, budgets, grounding and failure handling |
| [Versioned prompts](apps/ai/src/evalrag_ai/agent/prompts/v1/) · [Tests](apps/ai/tests/) | Prompt contracts, regression fixtures and acceptance scenarios |

---

Built by [Aryan Mishra](https://github.com/aryan-494) · [Repository](https://github.com/aryan-494/assay) · [CI runs](https://github.com/aryan-494/assay/actions)
