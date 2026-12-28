import json

import pytest

from evalrag_ai.agent.structured import (
    StructuredOutputError,
    normalize_query,
    parse_classification,
    parse_grades,
    parse_rewrite,
    parse_strict_json,
)


def category(call, *args, **kw):
    with pytest.raises(StructuredOutputError) as info:
        call(*args, **kw)

    return info.value.category


def test_valid_classification():
    assert parse_classification('{"label":"unsafe"}') == "unsafe"
    assert parse_classification(' {"label": "in_scope"}\n') == "in_scope"


@pytest.mark.parametrize("text,expected", [
    ('{"label":"in_scope","label":"unsafe"}', "duplicate_key"),
    ('{"label":NaN}', "non_finite_number"),
    ('{"label":Infinity}', "non_finite_number"),
    ('{"label":-Infinity}', "non_finite_number"),
    ('{"label":1e999}', "non_finite_number"),
    ('{"label":"in_scope","x":1}', "fields"),
    ("{}", "fields"),
    ('{"label":"other"}', "label"),
    ('{"label":["in_scope"]}', "label"),
    ('{"label":1}', "label"),
    ("[]", "not_object"),
    ('"in_scope"', "not_object"),
    ("null", "not_object"),
    ("", "empty"),
    ("   ", "empty"),
    ("```json\n{}\n```", "invalid_json"),
    ('{"label":"in_scope"} trailing', "invalid_json"),
    ('{"label":"in_scope"', "invalid_json"),
    ("x" * 600, "oversized"),
])
def test_hostile_classification(text, expected):
    assert category(parse_classification, text) == expected


def test_nested_depth_bomb_is_rejected_not_crashed():
    bomb = "[" * 100_000
    assert category(parse_strict_json, bomb, max_chars=200_000) == (
        "invalid_json"
    )


def test_huge_integer_does_not_crash():
    text = '{"label":' + "9" * 5000 + "}"
    assert category(parse_strict_json, text, max_chars=10_000) in (
        "invalid_json",
    )


def test_non_text_input():
    assert category(parse_strict_json, b"{}") == "not_text"
    assert category(parse_strict_json, None) == "not_text"


def rw(standalone, variants):
    return json.dumps({"standalone": standalone, "variants": variants})


def test_rewrite_dedupes_and_orders():
    assert parse_rewrite(rw("A b", ["a B", "c d", "c d."])) == (
        "A b", "c d",
    )


def test_rewrite_requires_novel_query():
    assert category(
        parse_rewrite, rw("a b", ["c"]), previous=("a b", "c")
    ) == "not_novel"


def test_rewrite_filters_previous():
    assert parse_rewrite(
        rw("a b", ["new one"]), previous=("a b",)
    ) == ("new one",)


@pytest.mark.parametrize("payload,expected", [
    ({"standalone": "x"}, "fields"),
    ({"standalone": "x", "variants": [], "y": 1}, "fields"),
    ({"standalone": 1, "variants": []}, "query_type"),
    ({"standalone": "", "variants": []}, "query_length"),
    ({"standalone": "  ", "variants": []}, "query_length"),
    ({"standalone": "x" * 501, "variants": []}, "query_length"),
    ({"standalone": "a\nb", "variants": []}, "query_type"),
    ({"standalone": "a\x00b", "variants": []}, "query_type"),
    ({"standalone": "x", "variants": "y"}, "variants"),
    ({"standalone": "x", "variants": ["a", "b", "c", "d"]}, "variants"),
    ({"standalone": "x", "variants": [1]}, "query_type"),
    ({"standalone": "x", "variants": [None]}, "query_type"),
    ({"standalone": "...", "variants": []}, "query_length"),
])
def test_hostile_rewrite(payload, expected):
    assert category(parse_rewrite, json.dumps(payload)) == expected


def g(items):
    return json.dumps({"grades": items})


def test_grades_map_by_ordinal_in_any_order():
    text = g([
        {"n": 2, "relevant": False},
        {"n": 1, "relevant": True},
        {"n": 3, "relevant": True},
    ])

    assert parse_grades(text, 3) == (True, False, True)


@pytest.mark.parametrize("items", [
    [],
    [{"n": 1, "relevant": True}],  # too few for 2
    [{"n": 1, "relevant": True}] * 2,  # duplicate ordinal
    [{"n": 1, "relevant": True}, {"n": 3, "relevant": True}],
    [{"n": 0, "relevant": True}, {"n": 1, "relevant": True}],
    [{"n": 1, "relevant": "true"}, {"n": 2, "relevant": True}],
    [{"n": 1, "relevant": 1}, {"n": 2, "relevant": True}],
    [{"n": True, "relevant": True}, {"n": 2, "relevant": True}],
    [{"n": 1.0, "relevant": True}, {"n": 2, "relevant": True}],
    [{"n": "1", "relevant": True}, {"n": 2, "relevant": True}],
    [{"n": 1, "relevant": True, "reason": "x"},
     {"n": 2, "relevant": True}],
    [{"n": 1}, {"n": 2, "relevant": True}],
    ["x", "y"],
    [{"n": 1, "relevant": True}] * 3,
])
def test_hostile_grades(items):
    with pytest.raises(StructuredOutputError):
        parse_grades(g(items), 2)


def test_grades_reject_extra_top_level_and_bad_counts():
    with pytest.raises(StructuredOutputError):
        parse_grades(
            '{"grades":[{"n":1,"relevant":true}],"x":1}', 1
        )

    for bad in (0, -1, True, "1", None):
        with pytest.raises(StructuredOutputError):
            parse_grades(g([]), bad)


def test_duplicate_key_inside_grade_item():
    text = '{"grades":[{"n":1,"n":2,"relevant":true}]}'
    assert category(parse_grades, text, 1) == "duplicate_key"


def test_normalize_query():
    assert normalize_query("  Hello,   WORLD? ") == "hello, world"
    assert normalize_query("ＡＢＣ") == "abc"


@pytest.mark.parametrize("character", [
    "\ud800", "\udc00", "\u202e", "\u200b", "\u2066",
])
def test_rewrite_rejects_unsafe_unicode(character):
    with pytest.raises(StructuredOutputError):
        parse_rewrite(rw("refund" + character, []))
