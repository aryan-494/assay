"""Authenticate the exact UTF-8 request bytes before parsing the query."""

import base64
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from uuid import UUID

import jwt

_FIELDS = frozenset(("iss", "aud", "iat", "exp", "wid", "uid", "rid", "bh"))
_HEADER = {"alg": "HS256", "typ": "JWT"}
_SEGMENT = re.compile(r"[A-Za-z0-9_-]+")


class InternalAuthError(Exception):
    """Map every rejection to the same HTTP 401 response."""


@dataclass(frozen=True, slots=True)
class Claims:
    workspace_id: UUID
    user_id: UUID
    request_id: UUID
    expires_at: int


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InternalAuthError
        result[key] = value
    return result


def _decode(part: str) -> bytes:
    if not _SEGMENT.fullmatch(part):
        raise InternalAuthError
    raw = base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=") != part.encode():
        raise InternalAuthError
    return raw


def _uuid(value: object) -> UUID:
    if not isinstance(value, str) or len(value) != 36:
        raise InternalAuthError
    parsed = UUID(value)
    if str(parsed) != value or not parsed.int:
        raise InternalAuthError
    return parsed


def verify_internal_token(
    token: object, *, secret: bytes, body: bytes,
    issuer: str = "assay-api", audience: str = "assay-ai",
) -> Claims:
    """Use a dedicated service key. Authorization remains the API's job."""
    if (not isinstance(token, str) or not 0 < len(token) <= 4096
            or not isinstance(body, bytes) or not isinstance(secret, bytes)
            or len(secret) < 32 or not secret.strip()
            or not isinstance(issuer, str) or not issuer.strip()
            or not isinstance(audience, str) or not audience.strip()):
        raise InternalAuthError
    try:
        head, payload, signature = map(_decode, token.split("."))
        if len(signature) != 32 or json.loads(
            head.decode("utf-8"), object_pairs_hook=_unique
        ) != _HEADER:
            raise InternalAuthError
        raw = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique)
        if type(raw) is not dict or raw.keys() != _FIELDS:
            raise InternalAuthError
        start, end = raw["iat"], raw["exp"]
        if type(start) is not int or type(end) is not int or not 0 < end - start <= 60:
            raise InternalAuthError

        claims = jwt.decode(
            token, secret, algorithms=["HS256"], issuer=issuer,
            audience=audience, leeway=5,
            options={"strict_aud": True, "require": sorted(_FIELDS)},
        )
        digest = claims["bh"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise InternalAuthError
        if not hmac.compare_digest(digest, hashlib.sha256(body).hexdigest()):
            raise InternalAuthError
        return Claims(_uuid(claims["wid"]), _uuid(claims["uid"]),
                      _uuid(claims["rid"]), claims["exp"])
    except (jwt.PyJWTError, ValueError, TypeError, OverflowError, RecursionError):
        raise InternalAuthError from None
