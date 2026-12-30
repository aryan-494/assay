"""Bounded JSON contract for the signed query endpoint.

Authentication must verify the exact bytes before this parser is called.
Only the trusted caller's signed claims determine workspace and user identity.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from uuid import UUID

MAX_BODY_BYTES = 96 * 1024
MAX_QUESTION_CHARS = 8000
MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 1000
MAX_TOP_K = 20
_FIELDS = {"question", "conversation", "index_config_id", "pipeline_config"}
_QUESTION_CONTROL = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069"
    r"\u2028\u2029\ud800-\udfff]"
)


class InvalidRequest(Exception):
    """Reject without echoing user data."""


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    role: str
    content: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class QueryRequest:
    question: str = field(repr=False)
    conversation: tuple[HistoryTurn, ...] = field(repr=False)
    index_config_id: UUID
    top_k: int

    def history(self) -> list[dict[str, str]]:
        return [{"role": t.role, "content": t.content} for t in self.conversation]


def _reject_constant(_):
    raise InvalidRequest


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise InvalidRequest
        result[name] = value
    return result


def _text(value: object, maximum: int, *, history: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum:
        raise InvalidRequest
    # Match the API's newline normalization. Never silently drop invalid input.
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    if not value.strip() or _QUESTION_CONTROL.search(value):
        raise InvalidRequest
    if history and any(unicodedata.category(c) in ("Cf", "Cs", "Zl", "Zp") for c in value):
        raise InvalidRequest
    return value.strip()


def _recipe(value: object) -> UUID:
    if not isinstance(value, str) or len(value) != 36:
        raise InvalidRequest
    parsed = UUID(value)
    if str(parsed) != value or not parsed.int:
        raise InvalidRequest
    return parsed


def parse_query(body: bytes) -> QueryRequest:
    if type(body) is not bytes or not 0 < len(body) <= MAX_BODY_BYTES:
        raise InvalidRequest
    try:
        raw = json.loads(body.decode("utf-8"), object_pairs_hook=_unique,
                         parse_constant=_reject_constant)
        if type(raw) is not dict or raw.keys() != _FIELDS:
            raise InvalidRequest
        config = raw["pipeline_config"]
        if type(config) is not dict or config.keys() != {"top_k"}:
            raise InvalidRequest
        top_k = config["top_k"]
        if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
            raise InvalidRequest
        turns = raw["conversation"]
        if type(turns) is not list or len(turns) > MAX_HISTORY_TURNS:
            raise InvalidRequest
        history = []
        for turn in turns:
            if (type(turn) is not dict or turn.keys() != {"role", "content"}
                    or turn["role"] not in ("user", "assistant")):
                raise InvalidRequest
            history.append(HistoryTurn(
                turn["role"], _text(turn["content"], MAX_HISTORY_CHARS, history=True)
            ))
        return QueryRequest(
            _text(raw["question"], MAX_QUESTION_CHARS), tuple(history),
            _recipe(raw["index_config_id"]), top_k,
        )
    except (ValueError, RecursionError, TypeError, OverflowError):
        raise InvalidRequest from None
