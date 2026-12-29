"""Settle the calls of a closed session that waited on a subagent which has ended too."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from cayu.events import Event, EventType
from cayu.execution_profiles import ExecutionProfileIdentity, event_with_execution_profile_authority
from cayu.execution_units import ToolRoundIdentity
from cayu.runtime._child_session_identity import ChildSessionKind, generate_child_session_id
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._tool_effect_state import (
    ToolEffectConflict,
    ToolEffectRecord,
    ToolEffectStateOwner,
    ToolEffectTerminal,
    effect_result_digest,
)
from cayu.runtime._tool_round_staging import _event_with_tool_round_authority
from cayu.sessions._invocation_lifecycle import active_invocation_execution_profile_from_checkpoint
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tools.base import ToolResult


async def subagent_calls_to_settle(
    *,
    store: SessionStore,
    session: Session,
    record: dict[str, Any],
    superseded: Callable[[Session], Awaitable[bool]],
) -> list[tuple[ToolEffectRecord, Session, ExecutionProfileIdentity]]:
    """The calls of an abandoned session that waited on a subagent which has ended too.

    ``record`` is the session's abandonment. Only one that lists calls of unknown outcome is
    looked into, with one keyed read for each.
    """

    calls = record["unknown_tool_calls"]
    if not calls:
        return []
    owner = ToolEffectStateOwner(store)
    active = active_invocation_execution_profile_from_checkpoint(
        await store.load_checkpoint(session.id)
    )
    if active is None:
        return []
    found: list[tuple[ToolEffectRecord, Session, ExecutionProfileIdentity]] = []
    for call in calls:
        effect = await owner.resolve_call(
            session, tool_round_id=call["tool_round_id"], tool_call_id=call["tool_call_id"]
        )
        if (
            effect is None
            or effect.state != "outcome_unknown"
            or effect.child_recovery_arguments is None
            or active.profile.fingerprint != effect.intent.execution_profile_fingerprint
        ):
            continue
        # The ID follows from the call, so this is the subagent that it started.
        child = await store.load(
            generate_child_session_id(
                kind=ChildSessionKind.SUBAGENT,
                parent_session_id=session.id,
                logical_spawn_id=effect.intent.idempotency_key,
            )
        )
        if (
            child is not None
            and child.parent_session_id == session.id
            and (
                child.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}
                or await superseded(child)
            )
        ):
            found.append((effect, child, active.profile))
    return found


async def settle_closed_subagent_calls(
    *,
    store: SessionStore,
    writer: RuntimeEventWriter,
    session: Session,
    record: dict[str, Any],
    superseded: Callable[[Session], Awaitable[bool]],
) -> None:
    """Record that such a call failed, so that nothing keeps its session from being deleted.

    A call that waits on a subagent is held as one of unknown outcome, because its session
    could still go on with the subagent's answer. Once both have ended nothing can. All that
    the call did outside its session is the subagent's own, which keeps its own record of each
    call. Any other call of unknown outcome stays.
    """

    owner = ToolEffectStateOwner(store)
    for effect, child, profile in await subagent_calls_to_settle(
        store=store, session=session, record=record, superseded=superseded
    ):
        intent = effect.intent
        identity = ToolRoundIdentity(
            model_step_id=intent.model_step_id,
            model_attempt_id=intent.model_attempt_id,
            tool_round_id=intent.tool_round_id,
        )
        result = ToolResult(
            content="The session was closed while it waited for this subagent, which has ended.",
            is_error=True,
            structured={"recovery_reason": "session_closed", "child_session_id": child.id},
        ).model_dump(mode="json")
        event = writer.prepare(
            event_with_execution_profile_authority(
                _event_with_tool_round_authority(
                    Event(
                        type=EventType.TOOL_CALL_FAILED,
                        session_id=session.id,
                        interaction_id=intent.interaction_id,
                        agent_name=intent.agent_name,
                        environment_name=intent.environment_name,
                        tool_name=intent.tool_name,
                        payload={
                            **identity.payload(),
                            "tool_call_id": intent.tool_call_id,
                            "idempotency_key": intent.idempotency_key,
                            **({"approval_id": intent.approval_id} if intent.approval_id else {}),
                            **({"input_id": intent.pause_id} if intent.pause_id else {}),
                            "recovered": True,
                            "result": result,
                        },
                    ),
                    identity,
                    "approval_id",
                    "input_id",
                ),
                profile,
            )
        )
        try:
            await owner.transition(
                effect,
                state="failed",
                run_epoch=session.run_epoch,
                terminal=ToolEffectTerminal(
                    event_id=event.id, result_digest=effect_result_digest(event.payload["result"])
                ),
                events=(event,),
            )
        except ToolEffectConflict:
            # Another finisher, such as the sweep beside a person's close, settled it first.
            current = await owner.resolve_call(
                session, tool_round_id=intent.tool_round_id, tool_call_id=intent.tool_call_id
            )
            if current is None or current.state == "outcome_unknown":
                raise
            continue
        await writer.fan_out_persisted([event])
