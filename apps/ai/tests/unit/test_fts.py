from uuid import uuid4

import pytest

from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.fts import (
    allows_relaxed_matching,
    fts_search,
    min_terms_for,
)

@pytest.mark.parametrize("n,expected", [
    (1, 1),
    (2, 1),
    (3, 2),
    (4, 2),
    (5, 2),
    (6, 3),
    (10, 4),
])
def test_min_terms_for_relaxed_matches(n, expected):
    assert min_terms_for(n) == expected

@pytest.mark.parametrize("text,parsed", [
    ('"single sign-on"', ""),
    ("error -payment", ""),
    ("refund or shipping", ""),
    ("refund OR shipping", ""),
    ("error payment", "'error' & !'payment'"),
    ("refund shipping", "'refund' | 'ship'"),
])
def test_explicit_operators_prevent_relaxation(text, parsed):
    assert not allows_relaxed_matching(text, parsed)

@pytest.mark.parametrize("text", [
    "payment gateway timed out",
    "What does E-4417 mean?",
    "How does single-sign-on work?",
    "refund purchase",
])
def test_plain_questions_allow_relaxation(text):
    assert allows_relaxed_matching(text, "")

@pytest.mark.parametrize("overrides", [
    {"query": ""},
    {"query": "   "},
    {"query": "\x00"},
    {"query": "x" * 8001},
    {"query": None},
    {"limit": 0},
    {"limit": 201},
    {"limit": True},
    {"limit": 1.5},
    {"timeout_ms": 0},
    {"timeout_ms": -1},
    {"timeout_ms": True},
    {"timeout_ms": 1.5},
])
def test_invalid_input_is_rejected_before_database_access(overrides):
    kwargs = {"query": "refund", **overrides}

    with pytest.raises(InvalidQuery):
        fts_search(
            None,
            workspace_id=uuid4(),
            index_config_id=uuid4(),
            **kwargs,
        )
