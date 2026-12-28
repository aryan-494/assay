# Cited Answer Generation Runbook

## Requirements

- Running PostgreSQL and SeaweedFS.
- Ingested workspace and valid index recipe.
- Worker database credentials.
- A Gemini API key with generation access.

## Configure generation

From apps/ai:

    read -rsp "Gemini API key: " GEMINI_API_KEY
    export GEMINI_API_KEY
    echo
    export LLM_MODEL=gemini-3.1-flash-lite

Never commit or log credentials.

## Generate an answer

Set WORKSPACE_ID to an authorized workspace UUID.

    .venv/bin/python -m evalrag_ai.agent.cli ask \
      --workspace "$WORKSPACE_ID" \
      --mode fts \
      "What is the refund policy?"

Supported modes: vector, fts, hybrid.

Use --json for authoritative JSON output, --rerank for optional
reranking, and --graph for LangGraph orchestration.

## Optional LangGraph setup

    export AGENT_VENV="$HOME/.local/share/assay/agent-py314"
    python3.14 -m venv "$AGENT_VENV"
    "$AGENT_VENV/bin/python" -m pip install -e '.[agent]' --group dev
    "$AGENT_VENV/bin/python" -m pip check

## Verification

    .venv/bin/python -m pytest -q -m "not chaos" --tb=short

    "$AGENT_VENV/bin/python" -m pytest \
      tests/manual/agent_graph.py -v --tb=short

## Opt-in live Gemini tests

    ASSAY_REAL_GEMINI_CHECK=1 \
    LLM_MAX_ATTEMPTS=1 \
    LLM_MAX_OUTPUT_TOKENS=256 \
    "$AGENT_VENV/bin/python" -m pytest \
      tests/manual/agent_real_gemini.py -v -s --tb=short

Live requests may consume quota or incur charges.

## Operational safeguards

- Streamed answers are provisional until finalization.
- Discard provisional output on failure.
- Duplicate request IDs are rejected rather than replayed.
- Unknown prices are marked price_known=false.
- Reconcile unfinished runs after abrupt process termination.
- Authorize external provider data processing.
- The CLI assumes a trusted operator.

Remove temporary credentials after testing:

    unset GEMINI_API_KEY

## Agentic retrieval

Enable the Day 11 pipeline explicitly:

    .venv/bin/python -m evalrag_ai.agent.cli ask \
      --workspace "$WORKSPACE_ID" \
      --mode hybrid \
      --agentic \
      "What is the refund policy?"

Optional settings:

    export AGENT_MAX_RETRIEVAL_RETRIES=2
    export AGENT_MAX_LLM_CALLS=12
    export AGENT_MIN_RELEVANT=1

AGENT_UTILITY_MODEL can select a separate utility model.

Add --graph to use LangGraph in the optional agent environment.

Run the offline graph tests:

    "$AGENT_VENV/bin/python" -m pytest \
      tests/manual/agentic_graph.py -v

Run live acceptance tests only with explicit opt-in:

    ASSAY_REAL_GEMINI_CHECK=1 \
      "$AGENT_VENV/bin/python" -m pytest \
      tests/manual/agentic_real_gemini.py -v -s

Live requests may consume quota. Provider failures end the run
rather than silently falling back to ungraded retrieval.

## Semantic verification

Enable verification explicitly with agentic retrieval:

    .venv/bin/python -m evalrag_ai.agent.cli ask \
      --workspace "$WORKSPACE_ID" \
      --mode fts \
      --agentic --verify --json \
      "What is the refund policy?"

For LangGraph execution, use the optional agent environment and
append --graph.

Optional configuration:

    export JUDGE_MODEL=gemini-3.1-flash-lite
    export VERIFY_MAX_REGENERATIONS=1
    export AGENT_MAX_LLM_CALLS=12

Verification requires --agentic. Generated drafts are buffered until
the verification decision completes.

A grounded result represents successful model-based verification and
server-side safeguards, not guaranteed factual correctness.

Run the optional graph acceptance tests:

    "$AGENT_VENV/bin/python" -m pytest \
      tests/manual/verify_graph.py -v --tb=short

Run the opt-in live verification tests:

    ASSAY_REAL_GEMINI_CHECK=1 \
    "$AGENT_VENV/bin/python" -m pytest \
      tests/manual/verify_real_gemini.py -v -s --tb=short

Live calls may consume quota or incur charges. Never commit API keys.
