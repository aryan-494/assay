"""Load allow-listed, versioned prompt resources."""

from __future__ import annotations

import re
from functools import lru_cache
from importlib.resources import files


SENTINEL = "INSUFFICIENT_CONTEXT"
DEFAULT_VERSION = "v1"

_NAMES = frozenset({
    "generate", "classify", "rewrite", "grade",
    "verify", "regenerate",
})
_VERSION = re.compile(r"v[0-9]{1,3}")


def load_prompt(
    name: str,
    version: str = DEFAULT_VERSION,
) -> str:
    if (
        not isinstance(name, str)
        or name not in _NAMES
        or not isinstance(version, str)
        or not _VERSION.fullmatch(version)
    ):
        raise ValueError("Unknown generation prompt.")

    return _load_prompt(name, version)


@lru_cache(maxsize=16)
def _load_prompt(name: str, version: str) -> str:
    path = files("evalrag_ai.agent").joinpath(
        "prompts", version, f"{name}.md"
    )

    if not path.is_file():
        raise ValueError("Unknown generation prompt version.")

    return path.read_text(encoding="utf-8").strip()
