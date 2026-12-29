"""How the runtime holds a controller's fork to its host-set limit on tool calls.

A host may enroll a fork controller with ``max_tool_calls_per_fork``. Each
session of the controller's fork lineage may then run at most that many tool
calls for real over its whole life. A call counts once it starts: its
``tool.call.started`` event is committed before the tool runs, so a call that
ran is always counted, and a replay after a crash writes no second start. A
simulated call runs nothing and is not counted.

The limit is applied where a round is planned, before any of its calls
starts. A call that planning already knows will not run never starts, so it is
never counted, live or after a crash: a call refused at the limit, a call its
policy denies and a call whose arguments are invalid. The calls that will run
take the room left in the order the model made them; a call past it is given a
denial that the runtime publishes as ``tool.call.blocked`` with ``denied_by``
``fork_tool_call_limit``, without its policy or its body. Every such decision is
written with the round's plan, so recovery reads it and never decides again.

The marks live in the plan's policy metadata, which a tool policy also writes,
so planning removes any a policy wrote in every session of a controller's fork
lineage, limited or not, and the marks are honoured only in such a session.
Outside every lineage the tool path is exactly what it is without this module.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any, Literal

from cayu.events import EventType
from cayu.runtime._fork_simulation import SIMULATED_FIELD
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.fork_overlays import session_metadata_in_fork_lineage
from cayu.tools.base import (
    _FORK_TOOL_CALL_LIMIT_DENIAL_SOURCE,
    _TOOL_POLICY_DENIAL_SOURCE,
    ToolResult,
)
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult

if TYPE_CHECKING:
    from cayu.runtime._runtime_records import RegisteredTool
    from cayu.sessions.records import Session
    from cayu.sessions.store import SessionStore

# The ``denied_by`` of a call refused at the limit, and its policy metadata key.
FORK_TOOL_CALL_LIMIT = _FORK_TOOL_CALL_LIMIT_DENIAL_SOURCE
# Marks another planned denial in a limited fork: it never starts, so it never counts.
# Runtime-owned and removed before the denial is published.
_NOT_STARTED = "fork_tool_call_limit_not_started"

_MARKS = frozenset({FORK_TOOL_CALL_LIMIT, _NOT_STARTED})

# The most started events one page reads; a fork pages through all of them.
_PAGE = 5000


def fork_tool_call_limit_result(maximum: int) -> ToolPolicyResult:
    """The plan's decision for a call past the fork's limit: it is not run.

    The reason is the runtime's own text, so it reaches the model whatever the
    tool publishes, and tells it to finish with what it has.
    """

    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=(
            f"Not run: this fork has used its limit of {maximum} tool calls, set by the "
            "host. No further tool call will run in it. Answer with what you have."
        ),
        metadata={FORK_TOOL_CALL_LIMIT: maximum},
    )


def is_fork_tool_call_limit_result(result: ToolPolicyResult | None) -> bool:
    """Whether ``result`` is a plan's refusal at the fork's tool-call limit."""

    return (
        result is not None
        and result.decision is ToolPolicyDecision.DENY
        and type(result.metadata.get(FORK_TOOL_CALL_LIMIT)) is int
    )


def not_started_denial(result: ToolPolicyResult) -> ToolPolicyResult:
    """A planned denial in a limited fork, marked so the call never starts."""

    return result.model_copy(update={"metadata": {**result.metadata, _NOT_STARTED: True}})


def planned_not_to_start(result: ToolPolicyResult | None) -> bool:
    """Whether the plan decided this call never starts: refused at the limit or denied."""

    return is_fork_tool_call_limit_result(result) or (
        result is not None
        and result.decision is ToolPolicyDecision.DENY
        and result.metadata.get(_NOT_STARTED) is True
    )


def without_limit_marks(result: ToolPolicyResult) -> ToolPolicyResult:
    """A policy's own result with the runtime's limit marks removed, so it can't forge them."""

    if _MARKS.isdisjoint(result.metadata):
        return result
    metadata = {key: value for key, value in result.metadata.items() if key not in _MARKS}
    return result.model_copy(update={"metadata": metadata})


def limit_marks_apply(result: ToolPolicyResult | None, session: Session) -> bool:
    """Whether ``result`` carries a limit mark that the runtime wrote and must honour.

    Only in a session of a controller's fork lineage, where planning removes
    the marks from every policy result before writing its own, so a mark there
    is always the runtime's. Honoured whatever the limit is now: a plan's
    refusal stays a refusal if the host raises or removes the limit, or the
    controller is gone. Outside every lineage a mark-shaped key is a policy's
    own and changes nothing.
    """

    return planned_not_to_start(result) and session_metadata_in_fork_lineage(session.metadata)


def fork_tool_call_limit_applies(pending_round: Any, session: Session) -> bool:
    """Whether recovery honours this round's refusals at a fork's tool-call limit.

    When the round's plan holds one, in a session of a controller's fork
    lineage, whatever the limit is now; otherwise every call takes the
    ordinary recovery path.
    """

    return session_metadata_in_fork_lineage(session.metadata) and any(
        recovered_limit_refusal(call) is not None for call in pending_round.tool_calls
    )


def planned_denial_publication(
    result: ToolPolicyResult,
    *,
    limit_applies: bool,
    secret_resolution_scope: Literal["static", "dynamic", "unknown"],
    registered_tool: RegisteredTool | None,
    arguments: dict[str, Any],
    arguments_state: Literal["finalized", "unavailable"] = "finalized",
) -> tuple[ToolPolicyResult, str]:
    """How a planned denial is published, and its ``denied_by``, on every path.

    A refusal at the limit is the runtime's own text and is published as is, and so is
    what a held call is answered with once it was settled.
    Any other denial is published as production publishes it, without the
    runtime's not-started mark. Without ``limit_applies`` this is exactly the
    ordinary denial. A call planned as invalid is validated again from its
    ``arguments``: the model gets that text, the runtime's own, and never the
    recorded reason, which a policy could have written.
    """

    from cayu.runtime import _approval_support as approval_support
    from cayu.runtime._held_tool_calls import runtime_hold_denial
    from cayu.runtime._tool_invocation.admission import _registered_tool_argument_error

    if limit_applies and is_fork_tool_call_limit_result(result):
        return result, FORK_TOOL_CALL_LIMIT
    if (denied_by := runtime_hold_denial(result)) is not None:
        return result, denied_by
    if result.metadata.get("reason") == "invalid_arguments":
        error = _registered_tool_argument_error(
            registered_tool,
            arguments,
            arguments_state=arguments_state,
        )
        if error is not None:
            invalid = ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason=error,
                metadata={"reason": "invalid_arguments"},
            )
            return invalid, _TOOL_POLICY_DENIAL_SOURCE
    return (
        approval_support.public_policy_denial_result(
            secret_resolution_scope=secret_resolution_scope,
            policy_result=published_denial(result) if limit_applies else result,
            publish_arguments=registered_tool is not None and registered_tool.publish_arguments,
            tool_schema=None if registered_tool is None else registered_tool.schema,
        ),
        _TOOL_POLICY_DENIAL_SOURCE,
    )


def published_denial(result: ToolPolicyResult) -> ToolPolicyResult:
    """``result`` as its terminal publishes it: without the runtime's not-started mark."""

    if _NOT_STARTED not in result.metadata:
        return result
    metadata = {key: value for key, value in result.metadata.items() if key != _NOT_STARTED}
    return result.model_copy(update={"metadata": metadata})


def recovered_limit_refusal(call: Any) -> tuple[ToolResult, dict[str, Any]] | None:
    """Recovery's answer to a planned call the fork's limit refused, or ``None``.

    The one place recovery decides about the limit. The plan holds the
    refusal, so the call never started and nothing needs reconciling, whatever
    its tool's effect. The answer is the live terminal's: the same result and
    ``tool.call.blocked`` fields.
    """

    metadata = getattr(call, "metadata", None)
    if (
        getattr(call, "policy_decision", None) != ToolPolicyDecision.DENY.value
        or not isinstance(metadata, dict)
        or type(metadata.get(FORK_TOOL_CALL_LIMIT)) is not int
    ):
        return None
    from cayu.runtime import _tool_execution as tool_execution

    decision = fork_tool_call_limit_result(metadata[FORK_TOOL_CALL_LIMIT])
    reason = tool_execution.policy_denial_reason(decision)
    return tool_execution.blocked_tool_result(decision, reason=reason), {
        "tool_name": call.tool_name,
        "denied_by": FORK_TOOL_CALL_LIMIT,
        "decision": decision.decision.value,
        "reason": reason,
        "metadata": dict(decision.metadata),
    }


# What a round continued after a pause (a wake, an approval) does with each call,
# against the fork's tool-call limit and its count as they are at the continuation.
# Decided once per continued round, before its first call is dispatched.
#
# | Call | Unchanged | Lowered | Raised | Removed | Lineage may run nothing |
# | --- | --- | --- | --- | --- | --- |
# | Terminal published | Kept | Kept | Kept | Kept | Kept |
# | Started, no terminal | Kept; counted once | Same | Same | Same | Same |
# | A wake's paused ``sleep_until`` | Completes; counts | Same | Same | Same | Same |
# | Approved call and its round's other gated calls (approval) | Run; count | Take room with the allowed calls in model order; past it, limit refusal (no approval event, no start) | Run; count | Run; count | Fork refusal; uncounted |
# | Planned to run, not started | Runs; counts | Earliest run while room is left; rest refused at the limit, uncounted | Runs; counts | Runs; counts | Fork refusal; uncounted |
# | Refused at the limit when planned | Limit refusal; uncounted | Same | Same | Same | Fork refusal |
# | Refused by allowance or policy | Same refusal; uncounted | Same | Same | Same | Same |
#
# A denied approval closes its round: nothing in it runs or counts. Decided once per
# continuation attempt, in memory: a refusal published or staged is kept, and a crash
# before that decides again at the restart. Refusals in one round can quote different
# limits (one from the plan keeps the limit it was planned under).
#
# Paths: live planning decides the plan; a continuation applies this table; round
# recovery and a host's resume dispatch no call that hadn't started, so only the
# "refused when planned" rows apply there, as planned, with no lineage check. A limit
# refusal is published as when planned (``denied_by`` ``fork_tool_call_limit``,
# after-tool hooks see it); a fork refusal runs no hook. The lineage and the
# allowance are asked first, so a call they refuse now gets their refusal. A wake's
# paused call (the ``sleep_until`` it answers) takes its room before the rest.


def _wakes(pending_call: Any) -> bool:
    """Whether a paused call completes at its continuation without a person's approval."""

    return pending_call.policy_decision == ToolPolicyDecision.ALLOW.value


async def continuation_limit_refusals(
    *,
    session: Session,
    registered_agent: Any,
    tool_calls: list[Any],
    pending_by_id: Mapping[str, Any],
    finished_ids: Collection[str],
    paused_call_id: str | None,
    tool_round_id: str,
    approved: bool,
    session_store: SessionStore,
    fork_tool_call_limit: Callable[[Session], Awaitable[int | None]] | None,
    lineage_or_allowance_refuses: Callable[[str], Awaitable[bool]],
) -> dict[str, ToolPolicyResult]:
    """The limit refusals a continued round gives calls planned before a pause.

    A round planned before a pause (``sleep_until``, an approval) is
    dispatched at its continuation, perhaps after the host lowered the limit.
    Every planned-allowed real call that hasn't started is checked again, in
    the model's order, against the limit as it is now and the fork's count as
    it is now; one past it gets the limit refusal, which the continuation
    publishes as it publishes any planned denial. On an approved approval
    continuation (``approved``) every call it will dispatch takes room in the
    model's order: each planned-allowed call, each sibling its policy gated
    (one approval releases them all) and the approved call itself; one past the
    room gets the limit refusal, with no granted event, no start and no
    dispatch. On a wake the paused call (``sleep_until``) is the one exception:
    it completes and counts, and takes its room first.
    Nothing that started, nothing with a terminal, and no planned refusal is
    decided again. Decided once per continuation attempt, in memory: a refusal
    already published or staged is kept, and a crash before that decides again
    at the restart, against the limit then. Empty without a limit. The table
    above this function is the whole rule.
    """

    from cayu.approvals.tools import ToolPolicyEvidence
    from cayu.runtime._fork_simulation import simulated_call
    from cayu.runtime._tool_invocation.admission import _registered_tool_argument_error
    from cayu.sessions import _pending_approval_reader as pending_approval_reader

    released = {ToolPolicyDecision.ALLOW.value}
    if approved:
        released.add(ToolPolicyDecision.REQUIRE_APPROVAL.value)
    # Only a wake's paused call completes without being decided again.
    reserved_paused_id = None if approved else paused_call_id

    limit = None if fork_tool_call_limit is None else await fork_tool_call_limit(session)
    if limit is None:
        return {}
    runtime_tools = tuple(registered_agent.runtime_tools)
    started = await started_tool_call_ids(session_store, session.id, tool_round_id)
    room: int | None = None
    refusals: dict[str, ToolPolicyResult] = {}
    for tool_call in tool_calls:
        pending_call = pending_by_id.get(tool_call.id)
        if (
            pending_call is None
            or tool_call.id == reserved_paused_id
            or tool_call.id in finished_ids
            or tool_call.id in started
            or pending_call.policy_decision not in released
            # The evidence as every other reader of the plan takes it.
            or pending_approval_reader.effective_tool_policy_evidence(pending_call)
            is not ToolPolicyEvidence.AUTHORITATIVE
            or tool_call.name in runtime_tools
            or registered_agent.executable_tool(tool_call.name) is None
            or simulated_call(session, registered_agent, tool_call) is not None
            or _registered_tool_argument_error(
                registered_agent.executable_tool(tool_call.name),
                tool_call.arguments,
                arguments_state=tool_call.arguments_state,
            )
            is not None
            or await lineage_or_allowance_refuses(tool_call.name)
        ):
            continue
        if room is None:
            # The paused call completes at the continuation and is never decided
            # again; its start is written then, so it takes its room first.
            paused = next((call for call in tool_calls if call.id == reserved_paused_id), None)
            paused_counts = (
                paused is not None
                and paused.id in pending_by_id
                and _wakes(pending_by_id[paused.id])
                and paused.id not in started
                and paused.name not in runtime_tools
                and registered_agent.executable_tool(paused.name) is not None
                and simulated_call(session, registered_agent, paused) is None
            )
            room = max(
                0,
                limit
                - await counted_fork_tool_calls(
                    session_store, session.id, runtime_tools=runtime_tools
                )
                - int(paused_counts),
            )
        if room == 0:
            refusals[tool_call.id] = fork_tool_call_limit_result(limit)
            continue
        room -= 1
    return refusals


async def started_tool_call_ids(
    session_store: SessionStore, session_id: str, tool_round_id: str
) -> set[str]:
    """The ids of one round's calls with a ``tool.call.started`` event.

    By round: a model may reuse a call id in a later round.
    """

    ids: set[str] = set()
    after: int | None = None
    while True:
        records = await session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_type=EventType.TOOL_CALL_STARTED,
                after_sequence=after,
                limit=_PAGE,
            )
        )
        ids.update(
            call_id
            for record in records
            if record.event.payload.get("tool_round_id") == tool_round_id
            and type(call_id := record.event.payload.get("tool_call_id")) is str
        )
        if len(records) < _PAGE:
            return ids
        after = records[-1].sequence


def _proves_no_dispatch(event: Any) -> bool:
    """Whether a terminal proves no dispatch happened under any start of its call.

    Only the terminal ``execute``'s policy-denial branch writes: blocked,
    ``denied_by`` ``tool_policy``, no ``blocked_by``. That branch runs in the
    invocation that wrote the start, before any dispatch, and a replay (which
    writes no start of its own) runs only a call whose fresh decision is ALLOW,
    so that terminal never sits under a start that dispatched. One exception
    is excluded: invalid arguments take the same branch, and a call whose
    arguments are invalid never starts, so a start beside that terminal can
    only be a retry's (a replay after a release changed the tool's schema).
    """

    payload = event.payload
    metadata = payload.get("metadata")
    return (
        event.type is EventType.TOOL_CALL_BLOCKED
        and payload.get("denied_by") == _TOOL_POLICY_DENIAL_SOURCE
        and "blocked_by" not in payload
        and not (isinstance(metadata, dict) and metadata.get("reason") == "invalid_arguments")
    )


async def counted_fork_tool_calls(
    session_store: SessionStore, session_id: str, *, runtime_tools: Collection[str] = ()
) -> int:
    """How many tool calls the session has dispatched, or may have, to a real tool.

    A start counts unless the terminal under its key proves that no dispatch
    happened under any start of that call (``_proves_no_dispatch``: the
    policy-denial terminal written beside the start). Not counted either: a
    simulated call's start, a call to a name the agent doesn't register (no
    ``effect``) and a runtime tool's (dynamic tool search). Every other blocked
    terminal leaves its start counted, since a dispatch may have happened
    under it: a replay blocked by a hook, refused at re-authorization or by the
    fork's allowance, a refusal recovery publishes for a started call, a
    command a command tool refused after its dispatch, and also a call a
    before-tool hook blocked at its first execution. So the count can be high
    by a call that was blocked, never low by one that ran. Each call counts
    once, by its round and id.
    """

    started: set[tuple[object, object]] = set()
    proven: set[tuple[object, object]] = set()
    after: int | None = None
    while True:
        records = await session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=(EventType.TOOL_CALL_STARTED, EventType.TOOL_CALL_BLOCKED),
                after_sequence=after,
                limit=_PAGE,
            )
        )
        for record in records:
            payload = record.event.payload
            key = (payload.get("tool_round_id"), payload.get("tool_call_id"))
            if record.event.type is EventType.TOOL_CALL_BLOCKED:
                if _proves_no_dispatch(record.event):
                    proven.add(key)
            elif (
                payload.get(SIMULATED_FIELD) is not True
                and "effect" in payload
                and record.event.tool_name not in runtime_tools
            ):
                started.add(key)
        if len(records) < _PAGE:
            return len(started - proven)
        after = records[-1].sequence


__all__ = [
    "FORK_TOOL_CALL_LIMIT",
    "continuation_limit_refusals",
    "counted_fork_tool_calls",
    "fork_tool_call_limit_applies",
    "fork_tool_call_limit_result",
    "is_fork_tool_call_limit_result",
    "limit_marks_apply",
    "not_started_denial",
    "planned_denial_publication",
    "planned_not_to_start",
    "published_denial",
    "recovered_limit_refusal",
    "started_tool_call_ids",
    "without_limit_marks",
]
