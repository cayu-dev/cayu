"""A server's account of the limit that refused a request, and its retry verdict.

An OpenAI-compatible service may refuse a request because a limit (a spending or rate
limit) would be exceeded, and say which limit in its error object::

    {"error": {"code": ..., "retryable": false, "scope": "organization",
               "reset_at": "2026-01-01T00:00:00Z",
               "refused_by": {"limit": "daily-spend", "changed_by": "organization_admin"}}}

Only those fields are read. Each is checked and bounded, a malformed or unknown value is
left out, and the result is untrusted evidence for people and applications; it never
grants a retry. Separately, the server's own retry verdict (``x-should-retry`` or the
error's ``retryable``) is read here, once, for every adapter that follows it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    import httpx

    from cayu.providers.base import ModelProviderError

PREFIX = "provider_limit_"
SCOPE_KEY = PREFIX + "scope"
RESET_AT_KEY = PREFIX + "reset_at"
NAME_KEY = PREFIX + "name"
CHANGED_BY_KEY = PREFIX + "changed_by"
LIMIT_KEYS = (SCOPE_KEY, RESET_AT_KEY, NAME_KEY, CHANGED_BY_KEY)
SHOULD_RETRY_HEADER = "x-should-retry"

# A scope and who can change a limit are snake_case words ("organization",
# "organization_admin"); a limit's name is a plain identifier.
_WORD = re.compile(r"[a-z][a-z0-9_]{0,63}")
_NAME = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
_MAX_TIMESTAMP_CHARS = 64


def server_retry_verdict(should_retry: str, retryable: object) -> bool | None:
    """The server's retry verdict from ``x-should-retry`` and the error's ``retryable``.

    Either one saying no is final; None means the server gave neither.
    """
    if should_retry == "false" or retryable is False:
        return False
    if should_retry == "true" or retryable is True:
        return True
    return None


def should_retry_header(response: httpx.Response) -> str:
    return response.headers.get(SHOULD_RETRY_HEADER, "").strip().lower()


def _reset_at(value: object) -> str | None:
    if type(value) is not str or len(value) > _MAX_TIMESTAMP_CHARS:
        return None
    try:
        instant = datetime.fromisoformat(value)
        if instant.tzinfo is None or instant.utcoffset() is None:
            return None
        # A time at the edge of the range can fall outside it once moved to UTC.
        return instant.astimezone(UTC).isoformat().replace("+00:00", "Z")
    except (ValueError, OverflowError):
        return None


def limit_fields(value: object, *, credential_values: tuple[str, ...] = ()) -> dict[str, str]:
    """Revalidate even caller-mutated evidence, returning fresh checked fields."""
    if type(value) is not dict:
        return {}
    value = cast("dict[str, Any]", value)
    fields: dict[str, str] = {}
    for key, pattern in ((SCOPE_KEY, _WORD), (NAME_KEY, _NAME), (CHANGED_BY_KEY, _WORD)):
        candidate = value.get(key)
        if type(candidate) is str and pattern.fullmatch(candidate) is not None:
            fields[key] = candidate
    reset_at = _reset_at(value.get(RESET_AT_KEY))
    if reset_at is not None:
        fields[RESET_AT_KEY] = reset_at
    if any(secret and secret in text for secret in credential_values for text in fields.values()):
        return {}
    return {key: fields[key] for key in LIMIT_KEYS if key in fields}


def _mapping(value: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else {}


def project_limit_refusal(error: object) -> dict[str, str]:
    """The limit fields of a provider error object; anything malformed is left out."""
    error = _mapping(error)
    refused_by = _mapping(error.get("refused_by"))
    return limit_fields(
        {
            SCOPE_KEY: error.get("scope"),
            RESET_AT_KEY: error.get("reset_at"),
            NAME_KEY: refused_by.get("limit"),
            CHANGED_BY_KEY: refused_by.get("changed_by"),
        }
    )


_Error = TypeVar("_Error", bound=Exception)


def retain_limit_refusal(error: _Error, fields: object) -> _Error:
    """Carry revalidated limit fields when an adapter rebuilds its exception type."""
    cast("Any", error).limit_refusal = limit_fields(fields)
    return error


def apply_server_refusal(
    failure: ModelProviderError, error: object, should_retry: str = ""
) -> None:
    """Make a failure final when the server says not to retry it, and keep its limit.

    Only a no is followed: a server saying yes does not make a request safe to send
    again, so an adapter's own classification stands then.
    """
    retryable = _mapping(error).get("retryable")
    if server_retry_verdict(should_retry, retryable) is False:
        failure.retryable = False
    fields = project_limit_refusal(error)
    if fields:
        failure.limit_refusal = fields
