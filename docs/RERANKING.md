# Running optional cross-encoder reranking

## Base installation

Ordinary vector, FTS and hybrid retrieval continue to work without
PyTorch or Sentence Transformers.

Reranking is disabled unless explicitly requested.

## Isolated CPU environment

The following versions were verified on WSL x86_64 with Python 3.14.4.

Run from `apps/ai`:

    export RERANK_VENV="$HOME/.local/share/assay/rerank-py314"

    mkdir -p "$(dirname "$RERANK_VENV")"
    python3 -m venv "$RERANK_VENV"

    "$RERANK_VENV/bin/python" -m pip install \
      --index-url https://download.pytorch.org/whl/cpu \
      --only-binary=:all: \
      "torch==2.16.0+cpu"

    "$RERANK_VENV/bin/python" -m pip install \
      -e ".[rerank]" \
      "torch==2.16.0+cpu"

    "$RERANK_VENV/bin/python" -m pip check

Install the CPU build before the optional extra to avoid accidentally
resolving a larger GPU build.

Other operating systems, Python versions and architectures may need
different PyTorch wheels.

## Download and cache the verified model

The verified revision is:

    export MODEL_REVISION=233902d25c440f23af6f7d6e94d2946bac0bee0a

First-time initialization requires access to the Hugging Face Hub.

    "$RERANK_VENV/bin/python" - <<'PY'
    import os
    from evalrag_ai.retrieval.cross_encoder import CrossEncoderReranker

    reranker = CrossEncoderReranker(
        revision=os.environ["MODEL_REVISION"],
        device="cpu",
    )

    print(f"Initialization: {reranker.prepare():.2f} ms")
    PY

The local environment and model cache should not be committed to Git.

## Search without reranking

Use the ordinary base virtual environment:

    .venv/bin/python -m evalrag_ai.retrieval.rerank_cli search \
      --workspace "$WORKSPACE_ID" \
      --mode hybrid \
      -k 5 \
      "How do refunds work?"

Set WORKSPACE_ID to a valid workspace UUID before running.

## Search with reranking

    "$RERANK_VENV/bin/python" -m evalrag_ai.retrieval.rerank_cli search \
      --workspace "$WORKSPACE_ID" \
      --mode hybrid \
      --rerank \
      --pool 50 \
      --revision "$MODEL_REVISION" \
      --offline \
      -k 5 \
      "How do refunds work?"

Add `--json` for machine-readable output.

The `--config` option selects a specific index recipe.

FTS mode does not require an embedding provider.
Vector and hybrid modes require the appropriate configured embedding
provider for the selected recipe.

The `--offline` option applies to the cross-encoder cache only.
It does not disable network access by a remote embedding provider.

## Evaluate retrieval quality

Use a JSON file containing labelled questions:

    [
      {
        "question": "How do refunds work?",
        "relevant": ["refunds.txt"]
      },
      {
        "question": "What is the payment error?",
        "relevant_document_ids": [
          "00000000-0000-0000-0000-000000000001"
        ]
      }
    ]

Replace example labels with actual document filenames or UUIDs.

Each case must specify one relevance-label format.

Run:

    "$RERANK_VENV/bin/python" scripts/rerank_check.py \
      --workspace "$WORKSPACE_ID" \
      --cases my_cases.json \
      --mode hybrid \
      --pool 50 \
      --candidates 50 \
      --revision "$MODEL_REVISION" \
      --offline \
      -k 3

Add `--json` to export structured metrics.

Both comparison arms share one retrieved candidate pool per question.
Initialization is measured rather than silently discarded.

## Manual real-model acceptance benchmark

Install development dependencies in the isolated environment:

    "$RERANK_VENV/bin/python" -m pip install \
      -e ".[rerank]" \
      --group dev \
      "torch==2.16.0+cpu"

Start the local PostgreSQL and SeaweedFS services and stop the worker
as required for database-backed tests.

With the verified model already cached, run from `apps/ai`:

    ASSAY_REAL_RERANK_CHECK=1 HF_HUB_OFFLINE=1 \
      "$RERANK_VENV/bin/python" -m pytest \
      tests/manual/rerank_real_model.py \
      -v -s --tb=short

This benchmark uses the real cross-encoder with simulated
vector embeddings against an ingested synthetic corpus.

It is not collected during normal pytest runs and does not
force automatic CI to install ML dependencies or download models.

## Operational considerations

- Reuse a loaded reranker instance to avoid repeated cold starts.
- Smaller candidate pools reduce inference costs but may reduce recall.
- Model failures are explicit; callers decide whether to fall back.
- Cross-encoder inference runs locally, outside database transactions.
- Use a pinned revision for reproducible comparisons.
- Search JSON contains retrieved passage content. Handle it as workspace data.
- Do not assume cross-encoder scores are probabilities.
- Choose pool size and reranking activation using measured quality
  and latency on representative labelled data.
