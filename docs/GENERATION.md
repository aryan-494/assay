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
