"""Strict validation of untrusted utility-model JSON.

Utility output is never shown to users. It is parsed here with a
deliberately narrow grammar: one JSON object, no duplicate keys, no
non-finite numbers, no extra fields, exact types and bounded sizes.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata

from collections.abc import Sequence


MAX_RESPONSE_CHARS = 8_000
MAX_QUERY_CHARS = 500
MAX_VARIANTS = 3

LABELS = frozenset({"in_scope", "chitchat", "unsafe"})


class StructuredOutputError(Exception):
    """The utility model returned an unusable response.

    The message is a fixed category and never echoes model output.
    """

    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


def _fail(category: str):
    raise StructuredOutputError(category)


def _no_duplicates(pairs):
    seen = {}

    for key, value in pairs:
        if key in seen:
            _fail("duplicate_key")

        seen[key] = value

    return seen


def _no_constant(_name):
    _fail("non_finite_number")


def _float(text):
    value = float(text)

    if not math.isfinite(value):
        _fail("non_finite_number")

    return value


def parse_strict_json(
    text: object,
    *,
    max_chars: int = MAX_RESPONSE_CHARS,
) -> dict:
    """Return one JSON object or raise StructuredOutputError."""

    if not isinstance(text, str):
        _fail("not_text")

    if len(text) > max_chars:
        _fail("oversized")

    if not text.strip():
        _fail("empty")

    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_no_constant,
            parse_float=_float,
        )
    except StructuredOutputError:
        raise
    except (ValueError, RecursionError):
        _fail("invalid_json")

    if not isinstance(value, dict):
        _fail("not_object")

    return value


def _exact_keys(value: dict, keys: set[str]) -> None:
    if set(value) != keys:
        _fail("fields")


_NON_PRINTING = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def normalize_query(text: str) -> str:
    """Key used for query de-duplication."""

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text.strip(" \t.?!,;:")


def _query(value: object) -> str:
    if (
        not isinstance(value, str)
        or _NON_PRINTING.search(value)
        or any(
            unicodedata.category(char) in ("Cf", "Cs", "Zl", "Zp")
            for char in value
        )
    ):
        _fail("query_type")

    value = value.strip()

    if not value or len(value) > MAX_QUERY_CHARS:
        _fail("query_length")

    if not normalize_query(value):
        _fail("query_length")

    return value


def parse_classification(text: object) -> str:
    value = parse_strict_json(text, max_chars=512)
    _exact_keys(value, {"label"})

    label = value["label"]

    if not isinstance(label, str) or label not in LABELS:
        _fail("label")

    return label


def parse_rewrite(
    text: object,
    *,
    previous: Sequence[str] = (),
    max_variants: int = MAX_VARIANTS,
) -> tuple[str, ...]:
    """Return novel, de-duplicated queries (standalone first).

    `previous` holds earlier normalized queries. At least one returned
    query must be new, otherwise a retry would repeat itself.
    """

    value = parse_strict_json(text)
    _exact_keys(value, {"standalone", "variants"})

    standalone = _query(value["standalone"])
    variants = value["variants"]

    if (
        not isinstance(variants, list)
        or len(variants) > max_variants
    ):
        _fail("variants")

    seen = set(previous)
    out = []

    for candidate in [standalone, *[_query(v) for v in variants]]:
        key = normalize_query(candidate)

        if key in seen:
            continue

        seen.add(key)
        out.append(candidate)

    if not out:
        _fail("not_novel")

    return tuple(out)


def parse_grades(text: object, passages: int) -> tuple[bool, ...]:
    """Exactly one {n, relevant} verdict per passage ordinal."""

    if (
        isinstance(passages, bool)
        or not isinstance(passages, int)
        or passages < 1
    ):
        _fail("passages")

    value = parse_strict_json(text)
    _exact_keys(value, {"grades"})

    grades = value["grades"]

    if not isinstance(grades, list) or len(grades) != passages:
        _fail("grades")

    verdicts: dict[int, bool] = {}

    for item in grades:
        if not isinstance(item, dict):
            _fail("grade_item")

        _exact_keys(item, {"n", "relevant"})

        n = item["n"]
        relevant = item["relevant"]

        if (
            isinstance(n, bool)
            or not isinstance(n, int)
            or not 1 <= n <= passages
            or n in verdicts
            or not isinstance(relevant, bool)
        ):
            _fail("grade_item")

        verdicts[n] = relevant

    return tuple(verdicts[n] for n in range(1, passages + 1))
