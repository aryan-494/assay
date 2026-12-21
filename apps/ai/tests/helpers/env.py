"""Read a variable from the real environment first, then from the same .env files the worker uses."""
from __future__ import annotations

import os

from dotenv import dotenv_values

from evalrag_ai.core.config import _ENV_FILES


def get_env(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    value = None
    for f in _ENV_FILES:  # later files win, like the settings loader
        if f.exists():
            value = dotenv_values(f).get(name) or value
    return value
