"""What the connector toolkits share: the client, refusals as tool errors, bounded answers and
the approval wrapper."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from cayu.connections import (
    CloudConnectionBroker,
    ConnectionCallError,
    ConnectionClient,
    ConnectionResponse,
    ConnectionSlot,
    retry_after_seconds,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools._errors import invalid_tool_arguments_result
from cayu.tools.base import Tool, ToolResult
from cayu.tools.policy import ApprovalFloorToolPolicy, ToolPolicy

_T = TypeVar("_T", bound=Tool)

#: The largest answer the model reads: a result's ``content``, in UTF-8 bytes.
ANSWER_BUDGET_BYTES = 60 * 1024
#: The terminal payload each toolkit tool declares. A result carries its answer twice, as the
#: model's ``content`` (escaped once more inside the payload's JSON) and as ``structured``, so
#: the bound holds a full answer twice with room for its escaping.
MAX_TERMINAL_PAYLOAD_BYTES = 160 * 1024
#: The largest serialized result a tool returns, leaving the runtime its own room.
_RESULT_BUDGET_BYTES = MAX_TERMINAL_PAYLOAD_BYTES - 4 * 1024
#: The longest argument an approval reason quotes.
_REASON_ARGUMENT_CHARACTERS = 80

_ADMIN = "An admin must bind the slot {slot} to a ready connection, or reconnect it."
_NOT_ALLOWED = "This call isn't allowed for this Agent on the slot {slot}; don't retry it."
_ADVICE = {
    "connection_unbound": _ADMIN,
    "connection_not_ready": _ADMIN,
    "connection_unavailable": _ADMIN,
    "credential_invalid": _ADMIN,
    "scope_not_allowed": _NOT_ALLOWED,
    "path_not_allowed": _NOT_ALLOWED,
    "method_not_allowed": _NOT_ALLOWED,
    "connector_not_brokered": _NOT_ALLOWED,
    "agent_credential_invalid": (
        "The Agent's own connections credential was refused; redeploy the Agent. Don't retry."
    ),
    "upstream_response_too_large": (
        "The answer was too large; ask for less (fewer rows or columns, or a smaller limit)."
    ),
    "message_not_own": (
        "Cayu Cloud has no record that this Agent posted that message, so it can't edit or "
        "delete it. Don't retry."
    ),
    "body_too_large": "The request is too large; send less.",
    "request_too_large": "The request is too large; send less.",
    # The slot uses each person's own connection: who is asking decides.
    "asker_required": (
        "The slot {slot} uses each person's own connection, so only the person who started this "
        "session, in their own signed-in request, can use theirs: never a schedule, background "
        "work, or someone else approving or resuming it. Don't retry it from here."
    ),
    "asker_expired": (
        "The person's identity lasts about two minutes from their request, and this turn ran "
        "longer; they ask again."
    ),
    "asker_invalid": (
        "Cayu Cloud didn't accept who is asking; the person asks again through the Agent's "
        "address. Don't retry it unchanged."
    ),
    "asker_not_member": (
        "The asking person is no longer in the Organization, so the slot {slot} can't use their "
        "connection. Don't retry."
    ),
    "own_connection_missing": (
        "The asking person hasn't connected their own account for the slot {slot}: they connect "
        "it in the Cayu Cloud portal or with `cayu cloud connections connect --own APP`, "
        "then ask again."
    ),
    "connector_personal_off": (
        "An admin turned people's own connections to this app off. An admin turns them "
        "on with `cayu cloud connectors personal APP --on`, or binds the slot {slot} to "
        "an Organization connection. Don't retry."
    ),
}
TEMPORARY = "A temporary failure; retry later."
_RATE_LIMITED = "Too many calls; retry after {delay}."


def declaring(
    tool: _T,
    slot: str,
    *,
    connectors: tuple[str, ...],
    scopes: tuple[str, ...],
    description: str,
    behavior: Mapping[str, Any] | None = None,
) -> _T:
    """``tool``, declaring the slot it calls through: the toolkit's connectors, the scopes the
    tool needs and the toolkit's description (``Tool.connection_slots``)."""

    if tool.execution_profile_identity is None:
        # Slot and toolkit options can change what an approved call does.
        # Do not put connection clients or raw configuration into the profile.
        material = json.dumps(
            [slot, behavior], sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        version = "1-" + hashlib.sha256(material.encode()).hexdigest()
        identity = ExecutionProfileBehaviorIdentity(
            name=f"cayu:connector:{tool.name}",
            behavior_version=version,
            implementation_version="1",
        )
        tool.spec = tool.spec.model_copy(update={"execution_profile_identity": identity})
    tool.connection_slots = (
        ConnectionSlot(name=slot, connectors=connectors, scopes=scopes, description=description),
    )
    return tool


def resolved_client(client: ConnectionClient | None) -> ConnectionClient | None:
    """The given client, else the broker Cayu Cloud bound this process to."""

    return client if client is not None else CloudConnectionBroker.from_environment()


def no_client_result() -> ToolResult:
    return error_result(
        "no_connection_client",
        "This process has no connection client.",
        "Outside Cayu Cloud, give the toolkit a client, such as LocalConnections.",
    )


def error_result(code: str, message: str, advice: str | None = None, **details: Any) -> ToolResult:
    """A tool error the model can act on: what failed, its code and what to do."""

    structured: dict[str, Any] = {"error": code, "message": message}
    if advice is not None:
        structured["advice"] = advice
    structured.update({name: value for name, value in details.items() if value is not None})
    content = f"{message} ({code})" + (f" {advice}" if advice else "")
    return ToolResult(content=content, structured=structured, is_error=True)


def invalid_arguments(message: str) -> ToolResult:
    return invalid_tool_arguments_result(ValueError(message))


def call_error_result(
    error: ConnectionCallError,
    slot: str,
    advice: Mapping[str, str] | None = None,
    *,
    write: bool = False,
    check: str = "check whether it did",
) -> ToolResult:
    """A call the client or broker refused, as a tool error naming its code and what to do;
    ``advice`` gives a toolkit's own words for some codes.

    A ``write`` whose failure is ``ambiguous`` (the connector may have carried it out) is never
    advised to be retried: its result says ``ambiguous`` and to ``check`` first, in the
    toolkit's words for how (``"read the channel's latest messages"``)."""

    code = error.code
    if write and error.ambiguous:
        return ambiguous_write_result(code or "connection_failed", str(error), check)
    if code is None:
        return error_result(
            "connection_failed", str(error), TEMPORARY, retry_after_seconds=error.retry_after
        )
    if code == "too_many_calls":
        return rate_limited_result(str(error), error.retry_after)
    known = {**_ADVICE, **(advice or {})}
    if code in known:
        said = known[code].format(slot=slot)
    elif code.startswith("upstream_"):
        said = TEMPORARY
    else:
        said = "The call was refused; don't retry it unchanged."
    return error_result(code, str(error), said, retry_after_seconds=error.retry_after)


def ambiguous_write_result(code: str, message: str, check: str, **details: Any) -> ToolResult:
    """A write that may have taken effect before it failed: never advised to be retried before
    ``check``, in the toolkit's words for how."""

    return error_result(
        code,
        message,
        f"It may have taken effect; {check} before retrying.",
        ambiguous=True,
        **details,
    )


def rate_limited_result(message: str, retry_after: float | None) -> ToolResult:
    delay = "a short wait" if retry_after is None else f"{math.ceil(retry_after)} seconds"
    return error_result(
        "too_many_calls",
        message,
        _RATE_LIMITED.format(delay=delay),
        retry_after_seconds=retry_after,
    )


def connector_rate_limited(response: ConnectionResponse, connector: str) -> ToolResult:
    return rate_limited_result(
        f"{connector} rate-limited the call.", retry_after_seconds(response.header("retry-after"))
    )


def json_body(response: ConnectionResponse) -> dict[str, Any] | None:
    """The connector's answer as a JSON object; None when it isn't one."""

    try:
        answer = json.loads(response.body)
    except ValueError:
        return None
    return answer if isinstance(answer, dict) else None


def answer_result(answer: Mapping[str, Any]) -> ToolResult:
    """A successful answer: compact JSON for the model, the same object for applications."""

    return ToolResult(
        content=json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
        structured=dict(answer),
    )


def storable(value: Any) -> Any:
    """``value`` with every string one a tool result can store: a NUL a connector's text may hold
    is written as ``\\x00``, and a lone surrogate as ``?``."""

    if isinstance(value, str):
        return value.replace("\x00", "\\x00").encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {storable(name): storable(item) for name, item in value.items()}
    if isinstance(value, list):
        return [storable(item) for item in value]
    return value


def answer_fits(result: ToolResult) -> bool:
    """Whether the model's answer is within its budget and the whole result within the
    tool's declared terminal payload."""

    if len(result.content.encode()) > ANSWER_BUDGET_BYTES:
        return False
    size = len(json.dumps(result.model_dump(mode="json"), ensure_ascii=False).encode())
    return size <= _RESULT_BUDGET_BYTES


def shortened(text: str, limit: int) -> tuple[str, bool]:
    """``text`` cut to ``limit`` characters, ending in an ellipsis when cut."""

    if len(text) <= limit:
        return text, False
    return text[: limit - 1] + "…", True


def reason_argument(value: object) -> str:
    """A model-given argument as an approval reason quotes it: printable, short."""

    text = "".join(character for character in str(value) if character.isprintable()).strip()
    return shortened(text, _REASON_ARGUMENT_CHARACTERS)[0] or "(none)"


@dataclass(frozen=True)
class IdentifiedReason:
    """An approval reason function with a stable ``execution_profile_identity``, so an approval
    floor that gives it keeps its sessions' execution profile across a restart, a pending
    approval included. ``name`` names it; ``version`` changes with the reason's words."""

    name: str
    reason: Callable[[Mapping[str, Any]], str]
    version: str = "1"

    def __call__(self, arguments: Mapping[str, Any]) -> str:
        return self.reason(arguments)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version=self.version, implementation_version=self.version
        )


def approval_policy(
    inner: ToolPolicy | None,
    reasons: Mapping[str, Callable[[Mapping[str, Any]], str]],
) -> ToolPolicy:
    return ApprovalFloorToolPolicy(reasons, inner)
