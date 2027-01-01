"""Versioned, allow-listed prompt resources for test-set generation."""
from __future__ import annotations

import re
from functools import lru_cache
from importlib.resources import files

NAMES = frozenset({"gen_single", "gen_multi", "gen_unanswerable", "critic", "critic_unanswerable", "support"})
_VERSION = re.compile(r"v[0-9]{1,3}")


def load_prompt(name: str, version: str = "v1") -> str:
    if not isinstance(name, str) or name not in NAMES or not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("Unknown test-set prompt.")
    return _load(name, version)


@lru_cache(maxsize=32)
def _load(name: str, version: str) -> str:
    path = files("evalrag_ai.testgen").joinpath("prompts", version, f"{name}.md")
    if not path.is_file():
        raise ValueError("Unknown test-set prompt version.")
    return path.read_text(encoding="utf-8").strip()
