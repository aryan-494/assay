"""A worker process for chaos tests: the real worker loop, with a deliberately slow fake embedder so there is time to kill it.

This file lives in scripts/ because it is test tooling. The production worker has no chaos switches.
Env: CHAOS_EMBED_DELAY (seconds per embedding call, default 0.4), CHAOS_WORKSPACE_IDS (comma separated; the worker only
touches those workspaces, so a chaos run can never grab real jobs).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalrag_ai.core.config import load_settings  # noqa: E402
from evalrag_ai.core.logging import setup_logging  # noqa: E402
from evalrag_ai.providers.embeddings import FakeEmbeddings  # noqa: E402
from evalrag_ai.storage import ObjectStore, S3Settings  # noqa: E402
from evalrag_ai.worker.handlers.ingest_document import Deps  # noqa: E402
from evalrag_ai.worker.main import run_worker  # noqa: E402
from evalrag_ai.worker.shutdown import ShutdownState  # noqa: E402


class SlowFake(FakeEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        time.sleep(float(os.environ.get("CHAOS_EMBED_DELAY", "0.4")))
        return super().embed_documents(texts)


def main() -> int:
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    settings = load_settings()
    workspaces = [UUID(w) for w in os.environ.get("CHAOS_WORKSPACE_IDS", "").split(",") if w] or None
    deps = Deps(settings, ObjectStore(S3Settings.from_worker(settings)), SlowFake(settings.embedding_model))
    shutdown = ShutdownState(settings.shutdown_grace_seconds)
    shutdown.install_signal_handlers()
    run_worker(settings, deps, workspace_ids=workspaces, shutdown=shutdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
