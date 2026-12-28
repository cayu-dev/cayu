"""Shared creation and persistence contract for optional task concurrency keys."""

from typing import Annotated, TypeAlias

from pydantic import Field

# Set only by the dispatcher. The store claims such tasks of one session in their order.
DISPATCH_KEY_PREFIX = "cayu.dispatch/session:"


def session_concurrency_key(session_instance_fingerprint: str) -> str:
    """The key that every dispatch to one session carries."""

    return f"{DISPATCH_KEY_PREFIX}{session_instance_fingerprint}"


def is_dispatch_key(key: str) -> bool:
    return key.startswith(DISPATCH_KEY_PREFIX)


ConcurrencyKey: TypeAlias = Annotated[
    str | None,
    Field(
        strict=True,
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@#=+-]*$",
        frozen=True,
        exclude_if=lambda value: value is None,
    ),
]
