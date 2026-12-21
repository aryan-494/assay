import logging

import pytest

from evalrag_ai.core.logging import setup_logging


@pytest.mark.parametrize("level", ["info", "INFO", "debug", "WARNING"])
def test_setup_logging_accepts_case_insensitive_levels(level: str) -> None:
    setup_logging(level)
    assert logging.getLogger().level == getattr(logging, level.upper())
