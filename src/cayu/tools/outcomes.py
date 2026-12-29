"""Detached, observational summaries of public tool-call events."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from cayu._validation import copy_durable_json_object
from cayu.events import EventType
from cayu.tools.base import _HELD_DENIAL_SOURCE, ToolResult

_TOOL_CALL_TERMINAL_DISPOSITIONS: dict[EventType, Literal["completed", "failed", "blocked"]] = {
    EventType.TOOL_CALL_COMPLETED: "completed",
    EventType.TOOL_CALL_FAILED: "failed",
    EventType.TOOL_CALL_BLOCKED: "blocked",
    EventType.TOOL_CALL_APPROVAL_DENIED: "blocked",
    EventType.TOOL_CALL_APPROVAL_EXPIRED: "blocked",
}

#: In a held call's policy metadata: the session it waits in, and what became of it when the
#: model was told, as a ``ToolCallProposalStatus`` value, ``"deleted"`` or ``"unknown"``.
HELD_TOOL_CALL_KEY = "held_tool_call"
HELD_TOOL_CALL_STATUS_KEY = "held_tool_call_status"
_COMPLETED = "completed"
# It waits, a person approved it and it is being carried out, or it ran. In any other the call
# was refused or it failed, and is counted as that.
STATUSES_STILL_HELD = frozenset({"pending_approval", "unsettled", _COMPLETED})


def tool_call_held(payload: Mapping[str, Any]) -> bool:
    """Whether a tool terminal's payload says that the call was held for a person.

    Nothing failed then and nobody refused the call, although its result is an error for the
    model: whoever counts errors or refusals counts neither.
    """

    return payload.get("denied_by") == _HELD_DENIAL_SOURCE


def tool_result_held(structured: Mapping[str, Any] | None) -> bool:
    """``tool_call_held`` for a reader that has only the result's ``structured`` part."""

    told = held_in_result(structured)
    return told is not None and told[1] in STATUSES_STILL_HELD


def held_in_result(structured: Mapping[str, Any] | None) -> tuple[str, object] | None:
    """The session a result says its call was held in, and the status it names."""

    if structured is None or structured.get("decision") != "deny":
        return None
    metadata = structured.get("metadata")
    if type(metadata) is not dict or type(name := metadata.get(HELD_TOOL_CALL_KEY)) is not str:
        return None
    return name, metadata.get(HELD_TOOL_CALL_STATUS_KEY)


def held_tool_call_ran(payload: Mapping[str, Any]) -> bool:
    """Whether a held call had been approved and had run before the model was told of it."""

    metadata = payload.get("metadata")
    return (
        tool_call_held(payload)
        and type(metadata) is dict
        and metadata.get(HELD_TOOL_CALL_STATUS_KEY) == _COMPLETED
    )


class ToolCallSummary(BaseModel):
    """One public call, correlated by session, round and call identity.

    Arguments are the redacted public projection, never private execution
    authority. ``None`` means unavailable; an empty object is a real argument
    value. Event indices refer to the invocation's consumed stream. A terminal
    event can appear without a start when resuming or recovering a prior call.
    A restarted call reports its latest attempt. Malformed optional arguments
    or results are unavailable; the original events remain in RunOutcome.events.
    ``failure_code`` is a stable ``RunFailureCode`` value for a failure the
    runtime classifies (``"tool_output_too_large"``), else ``None``.
    ``held`` is a call that a person decides beside the conversation
    (``ToolPolicyDecision.HOLD``): this run didn't execute it and nobody refused it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    session_id: str
    interaction_id: str | None = None
    tool_call_id: str
    correlation_id: str | None = None
    tool_round_id: str | None = None
    tool_name: str | None = None
    idempotency_key: str | None = None
    disposition: Literal["completed", "failed", "blocked", "held", "incomplete"]
    requested_arguments: dict[str, Any] | None = None
    effective_arguments: dict[str, Any] | None = None
    arguments_exact: bool | None = None
    result: ToolResult | None = None
    reason: str | None = None
    failure_code: str | None = None
    blocked_by: str | None = None
    start_event_id: str | None = None
    terminal_event_id: str | None = None
    start_index: int | None = None
    terminal_index: int | None = None

    @field_validator("requested_arguments", "effective_arguments", mode="before")
    @classmethod
    def detach_arguments(cls, value: object) -> dict[str, Any] | None:
        return None if value is None else copy_durable_json_object(value, "arguments")

    @field_validator("result", mode="before")
    @classmethod
    def detach_result(cls, value: object) -> ToolResult | None:
        if value is None:
            return None
        if isinstance(value, ToolResult):
            value = value.model_dump(mode="python")
        return ToolResult.model_validate(value)
