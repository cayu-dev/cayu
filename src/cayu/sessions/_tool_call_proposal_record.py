"""The runtime-owned record of the one call a proposal session may raise.

``tool_call_proposal_request`` binds this record to the ``RunRequest`` it
builds, and session creation stores it under a reserved metadata key. No HTTP
route, request metadata or metadata update can write that key, so a call that
matches it was proposed by application code, not written into a transcript by
whoever can start a run. Proposal-only tools are admitted only through it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from cayu._validation import canonical_durable_json_bytes
from cayu.sessions.invocation import InvocationOrigin, InvocationOriginTrust
from cayu.sessions.queries import HELD_TOOL_PROPOSAL_PROVIDER_NAME

if TYPE_CHECKING:
    from cayu.sessions.records import Session

TOOL_CALL_PROPOSAL_METADATA_KEY = "cayu:tool_call_proposal"
_CALL_KEYS = frozenset({"version", "tool_name", "tool_call_id", "arguments_sha256"})
# Only a held proposal has it.
_HELD_KEY = "held_taint_labels"
_RECORD_VERSION = 1
_RUNTIME_TOOL_CALL_PROPOSAL_TOKEN = object()
_RUNTIME_HELD_ORIGIN_TOKEN = object()


@dataclass(frozen=True, slots=True)
class _RuntimeToolCallProposal:
    """Process-local proof that ``tool_call_proposal_request`` wrote the record."""

    token: object
    record: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class HeldToolCall:
    """Makes a proposal wait for a person, whatever the tool policy allows.

    Such a call was held back in another session. Its own session is new, so the policy
    can't see there what it held the call for: ``taint_labels`` carries the labels that
    were active, and what the policy would allow needs an approval.
    """

    taint_labels: frozenset[str] = frozenset()
    # The person whom Cayu's server verified started the conversation, with a token that only
    # ``held_in`` adds: a caller of the public methods can claim an origin, never a verified
    # one. The proposal's session keeps it as its own origin, so it isn't in the record.
    _origin: tuple[object, InvocationOrigin] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        labels = self.taint_labels
        if type(labels) is not frozenset or not all(type(x) is str and x for x in labels):
            raise TypeError("taint_labels must be a frozenset of non-empty strings.")
        if self._origin is not None and (
            type(self._origin) is not tuple or self._origin[0] is not _RUNTIME_HELD_ORIGIN_TOKEN
        ):
            raise TypeError("A verified origin comes from only the runtime.")

    @property
    def verified_origin(self) -> InvocationOrigin | None:
        return None if self._origin is None else self._origin[1]


def held_in(conversation: Session, taint_labels: Iterable[str]) -> HeldToolCall:
    """A call the runtime holds in ``conversation``, with the origin its server verified."""

    origin = conversation.invocation.origin
    return HeldToolCall(
        taint_labels=frozenset(taint_labels),
        _origin=(
            (_RUNTIME_HELD_ORIGIN_TOKEN, origin)
            if origin.trust is InvocationOriginTrust.SERVER_VERIFIED
            else None
        ),
    )


def proposal_arguments_sha256(arguments: Mapping[str, Any]) -> str:
    """Digest of a call's arguments in canonical durable JSON."""

    return sha256(canonical_durable_json_bytes(dict(arguments), "arguments")).hexdigest()


def tool_call_proposal_record(
    *,
    tool_name: str,
    tool_call_id: str,
    arguments: Mapping[str, Any],
    held: HeldToolCall | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "version": _RECORD_VERSION,
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "arguments_sha256": proposal_arguments_sha256(arguments),
    }
    if held is not None:
        record[_HELD_KEY] = sorted(held.taint_labels)
    return record


def runtime_tool_call_proposal_holder(record: Mapping[str, Any]) -> _RuntimeToolCallProposal:
    return _RuntimeToolCallProposal(
        _RUNTIME_TOOL_CALL_PROPOSAL_TOKEN, MappingProxyType(dict(record))
    )


def is_runtime_tool_call_proposal_holder(value: object) -> bool:
    return held_tool_call_proposal(value) is not None


def held_tool_call_proposal(value: object) -> dict[str, Any] | None:
    """The record in a genuine runtime holder; None for any other value."""

    if (
        type(value) is not _RuntimeToolCallProposal
        or value.token is not _RUNTIME_TOOL_CALL_PROPOSAL_TOKEN
    ):
        return None
    return dict(value.record)


def session_tool_call_proposal(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    """The record a session was created with, or None when it has no valid one."""

    record = metadata.get(TOOL_CALL_PROPOSAL_METADATA_KEY)
    if (
        type(record) is not dict
        or record.get("version") != _RECORD_VERSION
        or set(record) - {_HELD_KEY} != _CALL_KEYS
        or not all(
            type(record[key]) is str and record[key]
            for key in ("tool_name", "tool_call_id", "arguments_sha256")
        )
    ):
        return None
    labels = record.get(_HELD_KEY, [])
    if type(labels) is not list or not all(type(label) is str and label for label in labels):
        return None
    return dict(record)


def session_held_tool_call(session: Session) -> HeldToolCall | None:
    """What a session was held for, or None when its calls follow the tool policy alone.

    The session's provider name says it too, so a record that can't be read raises.
    """

    record = session_tool_call_proposal(session.metadata)
    if record is None or _HELD_KEY not in record:
        if session.provider_name == HELD_TOOL_PROPOSAL_PROVIDER_NAME:
            raise ValueError("The record of what this tool call was held for is unreadable.")
        return None
    return HeldToolCall(taint_labels=frozenset(record[_HELD_KEY]))


def session_proposes_call(
    session: Session, *, agent_name: str, tool_name: str, arguments: Mapping[str, Any]
) -> bool:
    """Whether a session was created to propose exactly this call."""

    record = session_tool_call_proposal(session.metadata)
    return (
        record is not None
        and session.agent_name == agent_name
        and record["tool_name"] == tool_name
        and record["arguments_sha256"] == proposal_arguments_sha256(arguments)
    )


def call_matches_tool_call_proposal(
    record: Mapping[str, Any], *, tool_name: str, tool_call_id: str, arguments: Mapping[str, Any]
) -> bool:
    try:
        digest = proposal_arguments_sha256(arguments)
    except (TypeError, ValueError):
        return False
    return (
        record["tool_name"] == tool_name
        and record["tool_call_id"] == tool_call_id
        and record["arguments_sha256"] == digest
    )
