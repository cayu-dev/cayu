"""A provider's refusal of a request on policy or safety grounds, provider-neutral.

A provider may decline a request because of what it asks for, not because it is
malformed, its credential is wrong or the service is busy. OpenAI says so with an error
code such as ``cyber_policy`` in an HTTP error body or a stream's ``response.failed`` /
``error`` event. The adapters map such a code to::

    {"provider_refusal": "policy", "provider_refusal_code": "cyber_policy"}

Only codes in a fixed vocabulary are recognised and kept; no provider message, request
identifier or unknown code crosses this boundary. A refusal is final on the model that
gave it (the adapter sets ``retryable`` to false), and it is the one non-retryable failure
an explicit ordinary-model failover may move past.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from cayu.providers.base import ModelProviderError

REFUSAL_KEY = "provider_refusal"
CODE_KEY = "provider_refusal_code"
POLICY = "policy"
# Error codes OpenAI and OpenAI-compatible services give a request they decline under a
# usage or safety policy. Each names the refusal, never a malformed request.
POLICY_REFUSAL_CODES = frozenset(
    {
        "content_filter",
        "content_policy_violation",
        "cyber_policy",
        "invalid_prompt",
        "moderation_blocked",
    }
)
# Where an OpenAI-compatible error object can name it: the error's own code or type, and
# the upstream code a router or gateway passes on beside its own.
_IDENTITY_FIELDS = ("code", "type", "provider_code")


def refusal_fields(value: object, *, credential_values: tuple[str, ...] = ()) -> dict[str, str]:
    """Revalidate even caller-mutated evidence, returning fresh constant-only fields."""
    if type(value) is not dict:
        return {}
    value = cast("dict[str, Any]", value)
    code = value.get(CODE_KEY)
    if (
        value.get(REFUSAL_KEY) != POLICY
        or type(code) is not str
        or code not in POLICY_REFUSAL_CODES
    ):
        return {}
    fields = {REFUSAL_KEY: POLICY, CODE_KEY: code}
    if any(secret and secret in text for secret in credential_values for text in fields.values()):
        return {}
    return fields


def policy_refusal(code: object) -> dict[str, str]:
    """The refusal fields for one provider code, or none for a code not in the vocabulary."""
    return refusal_fields({REFUSAL_KEY: POLICY, CODE_KEY: code})


def _mapping(value: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else {}


def project_policy_refusal(error: object) -> dict[str, str]:
    """The refusal an error object names by code; codes that disagree name none."""
    error = _mapping(error)
    metadata = _mapping(error.get("metadata"))
    codes = {
        candidate
        for candidate in (
            *(error.get(field) for field in _IDENTITY_FIELDS),
            metadata.get("provider_code"),
        )
        if type(candidate) is str and candidate in POLICY_REFUSAL_CODES
    }
    return policy_refusal(next(iter(codes))) if len(codes) == 1 else {}


def apply_refusal(failure: ModelProviderError, fields: object) -> None:
    """Record a checked refusal on a failure and make it final on this model."""
    fields = refusal_fields(fields)
    if fields:
        failure.provider_refusal = fields
        failure.retryable = False


def apply_policy_refusal(failure: ModelProviderError, error: object) -> None:
    """Classify a provider error object's policy refusal, if it names one."""
    apply_refusal(failure, project_policy_refusal(error))


def is_policy_refusal(failure: object) -> bool:
    return bool(refusal_fields(getattr(failure, "provider_refusal", None)))


_Error = TypeVar("_Error", bound=Exception)


def retain_policy_refusal(error: _Error, fields: object) -> _Error:
    """Carry revalidated refusal fields when an adapter rebuilds its exception type."""
    cast("Any", error).provider_refusal = refusal_fields(fields)
    return error
