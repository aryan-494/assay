"""Text normalization. Every stored character offset refers to text produced by this function.

Rules (idempotent: normalize(normalize(x)) == normalize(x)):
  - line endings become "\\n"; U+2028/2029 become "\\n"
  - control characters, NUL, lone surrogates, zero-width and BOM characters, soft hyphens are dropped
  - tabs and all other space separators (NBSP, thin space, ...) become one plain space; runs collapse to one space
  - spaces around newlines are removed; 3+ newlines collapse to a blank line ("\\n\\n")
  - Unicode NFC; leading and trailing whitespace removed
"""
from __future__ import annotations

import re
import unicodedata

_DROP = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"}
_SPACES = re.compile(r"[ ]+")
_AROUND_NL = re.compile(r" ?\n ?")
_MANY_NL = re.compile(r"\n{3,}")


def _clean(ch: str) -> str:
    if ch in "\n ":
        return ch
    if ch in "\u2028\u2029":
        return "\n"
    if ch in _DROP:
        return ""
    cat = unicodedata.category(ch)
    if cat == "Zs" or ch in "\t\f\v":
        return " "
    if cat in ("Cc", "Cs"):  # control (incl. NUL, \r handled earlier) and surrogates
        return ""
    return ch


def normalize_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(_clean(ch) for ch in text)
    text = _SPACES.sub(" ", text)
    text = _AROUND_NL.sub("\n", text)
    text = _MANY_NL.sub("\n\n", text)
    text = unicodedata.normalize("NFC", text)
    return text.strip()
