"""Tool calls proposed by application code instead of a model.

Workflow code that already knows the exact call it wants a person to approve
does not need a model turn. ``tool_call_proposal_request`` builds an ordinary
``RunRequest`` for the agent whose model step is replaced by a runtime-owned,
zero-priced control step that raises exactly the proposed call. Everything
after that is the ordinary session loop: the agent's tool policy (including
``GuardedToolPolicy`` guards) decides, an approval pauses the session in the
ordinary approval checkpoint where the Developer dashboard, ``cayu session``
and ``CayuApp.resolve_tool_approval`` find it, approval runs the tool, a denial
is recorded as ``tool.call.approval_denied``, and recovery after a restart is
the same as for a model-raised call. No model provider is called.

``CayuApp.propose_tool_call`` runs that request and summarizes the outcome. Run
the request yourself instead to attach it to a durable task (pass ``task_id``,
``task_worker_id`` and ``task_lease_expires_at``) or to stream its events.

The session keeps the exact call, the wait, the decision and the result until the
session is deleted, across a restart when the application uses a durable session store
(SQLite or PostgreSQL). ``CayuApp.read_tool_call_proposal`` reads where the call stands
from its session id, so an application needs no approval table of its own while it keeps
the session. An application that deletes sessions saves the outcomes it needs first
(``cayu guide long-running``). What else it may have to keep is under ``ToolApprovalRequest``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from cayu._validation import copy_durable_json_object
from cayu.approvals._recorded_decision import (
    ApprovalDecision,
    approval_ended_with_session,
    closed_approval_decision,
    recorded_approval_decision,
)
from cayu.approvals.actors import ResolutionActor
from cayu.events import Event, EventType
from cayu.messages import TextPart
from cayu.runtime._tool_call_proposals import (
    TOOL_CALL_PROPOSAL_MODEL,
    TOOL_CALL_PROPOSAL_PROVIDER_NAME,
    proposal_message,
)
from cayu.session_metadata import MAX_SESSION_TITLE_LENGTH
from cayu.sessions._model_failover import ModelTarget
from cayu.sessions._tool_call_proposal_record import HeldToolCall, tool_call_proposal_record
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.queries import HELD_TOOL_PROPOSAL_PROVIDER_NAME
from cayu.sessions.requests import (
    RunRequest,
    bind_runtime_tool_call_proposal,
    run_request_with_runtime_invocation,
)
from cayu.tools.base import ToolResult
from cayu.tools.policy import ToolPolicyDecision
from cayu.vaults.redaction import SecretRedactor

# One step raises the call; the second records that it settled.
_PROPOSAL_MAX_STEPS = 2
_PROPOSAL_OWNED_FIELDS = frozenset(
    {
        "agent_name",
        "messages",
        "target",
        "failover",
        "max_steps",
        "structured_output",
        "tool_completion",
        "loop_policies",
    }
)


class ToolCallProposalStatus(StrEnum):
    """Where a proposed tool call stands."""

    PENDING_APPROVAL = "pending_approval"
    """The call waits in the ordinary approval checkpoint."""
    COMPLETED = "completed"
    """The tool ran and returned a result."""
    FAILED = "failed"
    """The tool ran, or was meant to, and failed."""
    BLOCKED = "blocked"
    """A tool policy, guard or hook refused the call; no approval was requested."""
    DENIED = "denied"
    """A person denied the approval."""
    EXPIRED = "expired"
    """The approval expired before anyone approved it."""
    CLOSED = "closed"
    """``close_session`` ended the session before the call ran; it never will."""
    UNSETTLED = "unsettled"
    """The session stopped, or someone answered the approval, before the call settled."""


_TERMINAL_STATUS: dict[str, ToolCallProposalStatus] = {
    EventType.TOOL_CALL_COMPLETED: ToolCallProposalStatus.COMPLETED,
    EventType.TOOL_CALL_FAILED: ToolCallProposalStatus.FAILED,
    EventType.TOOL_CALL_BLOCKED: ToolCallProposalStatus.BLOCKED,
    EventType.TOOL_CALL_APPROVAL_DENIED: ToolCallProposalStatus.DENIED,
    EventType.TOOL_CALL_APPROVAL_EXPIRED: ToolCallProposalStatus.EXPIRED,
}

# What a session's own ending explains; any other status is the call's own.
_NOT_SETTLED = frozenset({ToolCallProposalStatus.UNSETTLED, ToolCallProposalStatus.CLOSED})
# A call whose session was closed before its own event said that it was turned down.
_TURNED_DOWN: dict[ApprovalDecision | None, ToolCallProposalStatus] = {
    "denied": ToolCallProposalStatus.DENIED,
    "expired": ToolCallProposalStatus.EXPIRED,
}
_DECISION_EVENTS = frozenset(
    {
        EventType.TOOL_CALL_APPROVED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.TOOL_CALL_APPROVAL_EXPIRED,
    }
)


def _actor(value: object) -> ResolutionActor | None:
    if type(value) is not dict:
        return None
    try:
        return ResolutionActor.model_validate(value)
    except ValueError:
        # Redaction for the reading application can leave an actor that isn't one.
        return None


def _call_decision(event: Event) -> ApprovalDecision:
    """The decision one of ``_DECISION_EVENTS`` records, with or without an ``approval_id``."""

    if event.type == EventType.TOOL_CALL_APPROVED:
        return "approved"
    if event.type == EventType.TOOL_CALL_APPROVAL_EXPIRED or event.payload.get("expired") is True:
        return "expired"
    return "denied"


def _decision_reason(event: Event) -> str | None:
    """The reason a person gave with the decision. An expiry's reason is Cayu's own."""

    if recorded_approval_decision(event) == "expired":
        return None
    reason = event.payload.get("reason")
    return reason if type(reason) is str else None


def _decision(event: Event) -> dict[str, Any]:
    return {
        "decided_by": _actor(event.payload.get("resolved_by")),
        "decided_at": event.timestamp,
        "decision_reason": _decision_reason(event),
    }


def _closed_decision(closed: dict[str, Any]) -> dict[str, Any]:
    """The same, of a decision that only the close tells."""

    decided_at, reason = closed.get("decided_at"), closed.get("reason")
    return {
        "decided_by": _actor(closed.get("resolved_by")),
        "decided_at": datetime.fromisoformat(decided_at) if type(decided_at) is str else None,
        "decision_reason": reason if type(reason) is str else None,
    }


def _is_deliberate_close(payload: Mapping[str, Any]) -> bool:
    """Whether ``close_session`` ended the session, unknown tool outcome or not."""

    return payload.get("abandoned") is True and payload.get("reason") == "session_closed"


class ToolCallProposalOutcome(BaseModel):
    """The state of one proposed call, read from its session's public events.

    ``approval_id``, ``tool_round_id`` and ``tool_call_id`` are the identifiers
    ``ToolApprovalRequest`` takes. ``result`` is set when the tool ran.
    ``reason`` carries a block or denial reason when the event recorded one,
    or the error the session failed with before the call settled.

    ``decision`` is what was decided on the approval (``approved``, ``denied`` or
    ``expired``), from the moment it is stored, and stays set whatever became of the
    call; it is ``None`` while nobody has answered and for a call that never asked anyone.

    ``decided_by`` and ``decided_at`` say who answered the approval and when, on an
    approved call too, whatever became of it. An expiry is decided by a ``SYSTEM``
    actor. ``decided_by`` is ``None`` when the decision named nobody, and all of them are
    when a denial ended the session and its own event isn't stored. ``decision_reason``
    is the reason a person gave with the approval or denial, when the event has it; it stays
    beside the ``reason`` of a call that was approved and then failed. An ``unsettled``
    call with ``decision`` or ``decided_at`` was answered, and is still being carried out
    or stopped before the answer was carried out or before the tool's result was recorded.

    ``closed_by`` and ``closed_at`` are set when ``close_session`` ended the session
    before the call settled, with that close's ``reason``. The status is ``closed``
    when the call never ran, and stays ``unsettled`` when it had started, because it
    may have had its effect. ``abandoned`` says that the session ended without its work
    finished and Cayu will never continue it, so an ``unsettled`` call stays unsettled;
    without it, the session can still be recovered.

    Cayu keeps all of this with the session: store the session id and read the outcome again
    with ``CayuApp.read_tool_call_proposal``. Deleting the session deletes the outcome;
    ``cayu guide long-running`` shows how to save it before that. The outcome doesn't hold
    the call's arguments. After the tool ran,
    ``RunOutcome.from_events(await app.session_store.load_events(session_id)).tool_calls``
    has the proposed (``requested_arguments``) and run (``effective_arguments``) arguments,
    with secrets redacted. They are ``None`` for a denied call, a call settled with
    ``recover_tool_approval``, a tool that keeps its arguments private, and an approval in a
    round of several calls; ``CayuApp.inspect_decided_approval`` shows the proposed ones that
    your human review policy names. In some
    environments neither an approval nor a denial has its reason (``ToolApprovalRequest``
    says which).

    ``approval_refusal`` says why approving a ``pending_approval`` call would be
    refused by the application that read it, for example after a deploy changed the
    tool's ``behavior_version`` or after the session's execution deadline passed.
    A build that matches can still approve it, and so can an approval with a new
    ``execution_deadline`` once the session's own passed. ``docs/runtime-contracts.md``
    says when it can be denied or closed. Only ``read_tool_call_proposal`` sets it;
    ``from_events`` has no application to ask.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    session_id: str
    status: ToolCallProposalStatus
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_round_id: str | None = None
    approval_id: str | None = None
    result: ToolResult | None = None
    reason: str | None = None
    decision: ApprovalDecision | None = None
    decided_by: ResolutionActor | None = None
    decided_at: datetime | None = None
    decision_reason: str | None = None
    closed_by: ResolutionActor | None = None
    closed_at: datetime | None = None
    abandoned: bool = False
    approval_refusal: str | None = None

    @classmethod
    def from_events(cls, events: Iterable[Event]) -> ToolCallProposalOutcome:
        """Summarize a proposal session from its events, in order.

        Pass the events ``app.run`` yielded for the proposal, or later the
        session's persisted events, to learn whether it is still pending.
        """

        session_id: str | None = None
        status = ToolCallProposalStatus.UNSETTLED
        fields: dict[str, Any] = {}
        session_error: str | None = None
        started = False
        # What was decided on the approval that the call last waited for, by whichever
        # event says so first, and who decided it.
        decided: ApprovalDecision | None = None
        decision_fields: dict[str, Any] = {}
        # What the session's latest failure says, until a later call event supersedes it.
        ending: dict[str, Any] = {}
        for event in events:
            if type(event) is not Event:
                raise TypeError("events must contain Event instances.")
            session_id = session_id or event.session_id
            payload = event.payload
            terminal = _TERMINAL_STATUS.get(event.type)
            if event.type == EventType.SESSION_FAILED:
                error = payload.get("error")
                session_error = error if type(error) is str else None
                if status is ToolCallProposalStatus.PENDING_APPROVAL:
                    # A failed (for example closed) session no longer waits
                    # for anyone, so nobody can answer its approval.
                    # A close says below what was decided before it.
                    if (
                        approval_ended_with_session(event) is None
                        and (failed_decision := recorded_approval_decision(event)) is not None
                    ):
                        status = ToolCallProposalStatus.DENIED
                        decided = failed_decision
                    else:
                        status = ToolCallProposalStatus.UNSETTLED
                ending = {"abandoned": payload.get("abandoned") is True}
                if status in _NOT_SETTLED and _is_deliberate_close(payload):
                    metadata = payload.get("metadata")
                    close = metadata if type(metadata) is dict else {}
                    ending["closed_by"] = _actor(close.get("resolved_by"))
                    ending["closed_at"] = event.timestamp
                    reason = close.get("reason")
                    if type(reason) is str:
                        session_error = reason
                    if decided is None and (told := closed_approval_decision(event)) is not None:
                        decided, decision_fields = told["decision"], _closed_decision(told)
                    fields.update(decision_fields)
                    if not started and not payload.get("tool_effect_outcome_unknown"):
                        # A call that was turned down would not have run without the close.
                        status = _TURNED_DOWN.get(decided, ToolCallProposalStatus.CLOSED)
                        if status is not ToolCallProposalStatus.CLOSED:
                            fields["reason"] = decision_fields["decision_reason"]
                continue
            waits = status is ToolCallProposalStatus.PENDING_APPROVAL
            if (
                event.type == EventType.SESSION_INTERRUPTED
                and waits
                and payload.get("interruption_type") == "operator_requested"
            ):
                # Someone stopped the session, which ended the approval with it.
                status = ToolCallProposalStatus.UNSETTLED
                continue
            decision = (
                _call_decision(event)
                if event.type in _DECISION_EVENTS
                else recorded_approval_decision(event)
            )
            if waits and decision is not None and event.type == EventType.SESSION_RESUMED:
                # The call's own events follow; a run limit can stop them from coming.
                status = ToolCallProposalStatus.UNSETTLED
                decided, decision_fields = decision, _decision(event)
                if decision != "expired":
                    fields.update(decision_fields)
                continue
            if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED:
                status = ToolCallProposalStatus.PENDING_APPROVAL
                decided, decision_fields = None, {}
                # A call asked about again has no answer yet.
                for name in _decision(event):
                    fields.pop(name, None)
            elif terminal is not None:
                # Expiry closes the round with a denial marked expired.
                status = ToolCallProposalStatus.EXPIRED if decision == "expired" else terminal
                result = payload.get("result")
                if type(result) is dict:
                    fields["result"] = ToolResult.model_validate(result)
                reason = payload.get("reason") or payload.get("block_reason")
                if type(reason) is str:
                    fields["reason"] = reason
            elif event.type in {EventType.TOOL_CALL_STARTED, EventType.TOOL_CALL_APPROVED}:
                # No longer awaiting a person, and not settled yet.
                status = ToolCallProposalStatus.UNSETTLED
                started = started or event.type == EventType.TOOL_CALL_STARTED
            else:
                continue
            # A later call event supersedes an earlier session failure.
            session_error = None
            ending = {}
            if event.type in _DECISION_EVENTS:
                decided = decision
                fields.update(_decision(event))
            if event.tool_name is not None:
                fields["tool_name"] = event.tool_name
            for name in ("tool_call_id", "tool_round_id", "approval_id"):
                value = payload.get(name)
                if type(value) is str:
                    fields[name] = value
        if session_id is None:
            raise ValueError("A proposal outcome needs at least one session event.")
        if status in _NOT_SETTLED and session_error is not None:
            # An unsettled call stays unsettled: a session that failed after the tool
            # started may have had its effect. The error says why it stopped.
            fields["reason"] = session_error
        return cls(session_id=session_id, status=status, decision=decided, **fields, **ending)


class ToolCallPreview(BaseModel):
    """What proposing one call would do now, decided without recording anything.

    ``decision`` is the tool policy's, or DENY when the call is stopped before the
    policy runs; ``blocked_by`` then says where (``unregistered``,
    ``tool_exposure`` or ``invalid_arguments``), and is ``tool_policy`` when the
    policy denied it. ``metadata`` is the policy result's metadata, such as the
    setting reading a ``SettingToolPolicy`` decided from.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    agent_name: str
    tool_name: str
    decision: ToolPolicyDecision
    blocked_by: (
        Literal["unregistered", "tool_exposure", "invalid_arguments", "tool_policy"] | None
    ) = None
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    proposal_only: bool = False
    effect: str | None = None


def _string_leaves(value: Any) -> Iterable[str]:
    if type(value) is str:
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _string_leaves(key)
            yield from _string_leaves(item)
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        # Any sequence, including Cayu's immutable JSON arrays.
        for item in value:
            yield from _string_leaves(item)


def _require_secret_free_proposal(
    redactor: SecretRedactor,
    *,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    tool_call_id: str | None,
) -> None:
    """Refuse a proposal that would record a registered secret in the transcript.

    Every string is checked as written, before JSON encoding: an escaped quote,
    backslash or newline would otherwise hide a secret from the redactor while
    ``json.loads`` still recovers it from the stored proposal. The arguments are
    first normalized by the same durable JSON copy the proposal message uses, so
    every container Cayu accepts as JSON (including its immutable arrays and
    mappings) is walked.
    """

    if arguments is not None and not isinstance(arguments, Mapping):
        raise TypeError("arguments must be a mapping.")
    normalized = copy_durable_json_object(dict(arguments or {}), "arguments")
    for text in _string_leaves([tool_name, tool_call_id, normalized]):
        if redactor.redact_text(text) != text:
            raise ValueError(
                "Tool call proposal contains a registered secret; bind the credential "
                "to the tool instead of passing it as an argument."
            )


def _require_secret_free_subject(redactor: SecretRedactor, *texts: str | None) -> None:
    """Refuse a subject that would record a registered secret in its sessions' title."""

    if any(text is not None and redactor.redact_text(text) != text for text in texts):
        raise ValueError(
            "The subject contains a registered secret; name what is asked about without it."
        )


def _require_unredacted_proposal_message(redactor: SecretRedactor, request: RunRequest) -> None:
    """Refuse a proposal whose stored message redaction would still change.

    Each string passed the check above, but the stored message escapes every
    quoted redaction marker, and a short registered secret can match inside
    that escape. The provider would then refuse the proposal, or not find it.
    """

    for message in request.messages:
        for part in message.content:
            if isinstance(part, TextPart) and redactor.redact_text(part.text) != part.text:
                raise ValueError(
                    "Tool call proposal would be altered by secret redaction when it is "
                    "recorded; a registered secret matches part of its stored form."
                )


# Arguments that name what a proposal is about, in the order they are looked for.
_TITLE_ARGUMENTS = ("title", "name", "subject", "summary")


def _proposal_title(tool_name: str, arguments: Mapping[str, Any]) -> str:
    """``Proposed <tool>``, followed by the call's own title when its arguments carry one."""

    for key in _TITLE_ARGUMENTS:
        value = arguments.get(key)
        if not isinstance(value, str):
            continue
        # A title takes no control characters (an ANSI escape, a bell); drop them.
        text = " ".join("".join(c if c.isprintable() else " " for c in value).split())
        if text:
            return f"Proposed {tool_name}: {text}"
    return f"Proposed {tool_name}"


def tool_call_proposal_request(
    agent_name: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    tool_call_id: str | None = None,
    _held: HeldToolCall | None = None,
    **request_fields: Any,
) -> RunRequest:
    """Build a ``RunRequest`` that raises one exact tool call for ``agent_name``.

    The call uses the agent's registered tools and tool policy. Other
    ``RunRequest`` fields, such as ``session_id``, ``title``, ``labels``,
    ``metadata``, ``budget_limits`` or the task attachment fields, pass through.
    The proposal owns ``messages``, ``target``, ``failover``, ``max_steps``,
    ``structured_output``, ``tool_completion`` and ``loop_policies``.

    The arguments are recorded in the session transcript as the proposal, so
    keep secrets out of them; bind credentials to the tool instead.
    """

    owned = sorted(_PROPOSAL_OWNED_FIELDS.intersection(request_fields))
    if owned:
        raise ValueError(f"A tool call proposal owns these RunRequest fields: {', '.join(owned)}.")
    if arguments is not None and not isinstance(arguments, Mapping):
        raise TypeError("arguments must be a mapping.")
    if _held is not None and type(_held) is not HeldToolCall:
        raise TypeError("_held must be a HeldToolCall.")
    call_id = tool_call_id or f"proposal-{uuid4().hex}"
    copied_arguments = copy_durable_json_object(dict(arguments or {}), "arguments")
    message = proposal_message(
        tool_name=tool_name, arguments=copied_arguments, tool_call_id=call_id
    )
    request_fields.setdefault(
        "title", _proposal_title(tool_name, copied_arguments)[:MAX_SESSION_TITLE_LENGTH]
    )
    request = RunRequest(
        agent_name=agent_name,
        messages=[message],
        target=ModelTarget(
            provider_name=(
                TOOL_CALL_PROPOSAL_PROVIDER_NAME
                if _held is None
                else HELD_TOOL_PROPOSAL_PROVIDER_NAME
            ),
            model=TOOL_CALL_PROPOSAL_MODEL,
        ),
        max_steps=_PROPOSAL_MAX_STEPS,
        **request_fields,
    )
    if _held is not None and (origin := _held.verified_origin) is not None:
        request = run_request_with_runtime_invocation(
            # The boundary that verified this origin, wherever the conversation went from there.
            request,
            source=SessionExecutionSource.HTTP_RUN,
            verified_origin=origin,
        )
    # The runtime-owned record is what admits a proposal-only tool: the
    # transcript text alone never does, because any caller that can start a
    # run can write a proposal envelope.
    bind_runtime_tool_call_proposal(
        request,
        tool_call_proposal_record(
            tool_name=tool_name, tool_call_id=call_id, arguments=copied_arguments, held=_held
        ),
    )
    return request


__all__ = [
    "ToolCallPreview",
    "ToolCallProposalOutcome",
    "ToolCallProposalStatus",
    "tool_call_proposal_request",
]
