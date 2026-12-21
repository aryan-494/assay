import random
import unicodedata

from evalrag_ai.ingestion.normalize import normalize_text


def test_line_endings_and_whitespace():
    assert normalize_text("a\r\nb\rc") == "a\nb\nc"
    assert normalize_text("a \t  b") == "a b"
    assert normalize_text("a \n  b") == "a\nb"
    assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"
    assert normalize_text("  \n hello \n ") == "hello"


def test_unicode_spaces_and_invisible_characters():
    assert normalize_text("a\u00a0b\u2009c") == "a b c"  # NBSP, thin space
    assert normalize_text("co\u00adop\u200bera\ufefftion") == "cooperation"  # soft hyphen, zero-width, BOM
    assert normalize_text("a\u2028b\u2029c") == "a\nb\nc"


def test_controls_nul_and_surrogates_removed():
    assert normalize_text("a\x00b\x07c\x1bd") == "abcd"
    assert normalize_text("ok\ud800bad") == "okbad"  # lone surrogate cannot be stored in Postgres


def test_nfc():
    assert normalize_text("e\u0301") == "\u00e9"
    assert unicodedata.is_normalized("NFC", normalize_text("A\u030a\u212b"))


def test_empty_and_whitespace_only():
    assert normalize_text("") == ""
    assert normalize_text(" \n\t\u00a0 ") == ""


def test_idempotent_on_random_text():
    rng = random.Random(7)
    alphabet = list("ab c\n\t\r\u00a0\u200b\u2028\x00e\u0301\u00e9.!?") + ["\n\n", "  ", "\ud800", "😀"]
    for _ in range(500):
        raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        once = normalize_text(raw)
        assert normalize_text(once) == once
        assert "\x00" not in once and "\r" not in once
