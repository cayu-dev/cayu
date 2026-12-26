"""Bearer credentials that a host checks against SHA-256 digests of its tokens.

Every authenticator that stores only digests accepts exactly the same
``Authorization`` headers, digests the same way and compares the same way, from
these rules. ``BearerTokenAuth`` is the public one.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from starlette.requests import HTTPConnection

_ValueT = TypeVar("_ValueT")

# RFC 6750 b64token: the only credential syntax a bearer header may carry.
BEARER_CREDENTIAL = re.compile(r"[A-Za-z0-9\-._~+/]+=*")
# How a host configures a token it holds only as a digest.
TOKEN_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def token_digest(token: str) -> bytes:
    """The SHA-256 digest a host compares a presented bearer token by."""

    return hashlib.sha256(token.encode("ascii")).digest()


def configured_digest(value: object) -> bytes | None:
    """The digest a host configured as 64 lowercase hex characters, or ``None`` for anything else."""

    if type(value) is not str or TOKEN_SHA256_HEX.fullmatch(value) is None:
        return None
    return bytes.fromhex(value)


def matching_value(presented: bytes, entries: Iterable[tuple[bytes, _ValueT]]) -> _ValueT | None:
    """The value configured for the presented digest, or ``None``.

    Compares with every entry in constant time, without an early exit, so timing
    does not reveal which entry matched.
    """

    matched = None
    for digest, value in entries:
        if hmac.compare_digest(presented, digest):
            matched = value
    return matched


def presented_bearer_digest(request: HTTPConnection) -> bytes | None:
    """The digest of the request's bearer credential, or ``None`` without exactly one.

    A missing, repeated or malformed ``Authorization`` header, or another
    scheme, presents no credential.
    """

    headers = request.headers.getlist("authorization")
    if len(headers) != 1:
        return None
    scheme, separator, credential = headers[0].partition(" ")
    if (
        separator != " "
        or scheme.lower() != "bearer"
        or BEARER_CREDENTIAL.fullmatch(credential) is None
    ):
        return None
    return token_digest(credential)
