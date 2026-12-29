"""``CayuApp.run_tool_call_once``: one named tool call, safe to ask for again.

The proposal session is the whole record. It says whether the call was raised, what came
of it, and which process owns it, so a repeat of the request only has to read it, or to
continue it when its owner is lost. Continuing goes through ``app.resume``, which fences
the lost owner and decides whether an interrupted call may run again.

The record lasts as long as the session: across restarts in a durable session store, and
until the session is deleted. A deleted session's id is refused while the store keeps the
deletion's receipt; where nothing is left, the call runs as a new one.
An application stores only the session id, or what it builds
the id from, and reads the outcome back by asking again or with
``CayuApp.read_tool_call_proposal``.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from cayu.approvals.proposals import ToolCallProposalOutcome, ToolCallProposalStatus
from cayu.events import EventType
from cayu.messages import Message
from cayu.resource_access import _runtime_owned_store_access
from cayu.runtime import _tool_call_replay as tool_call_replay
from cayu.runtime._abandoned_session_recovery import (
    ABANDONED_EXECUTION_RECOVERED,
    _abandoned_execution,
    takeover_interrupts,
)
from cayu.runtime._failure_ownership import recover_unattended
from cayu.runtime._interruption_coordinator import _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY
from cayu.runtime._session_checkpoint_admission import _require_released_predecessor
from cayu.sessions import _page_reads as page_reads
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions._terminal_evidence import _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED
from cayu.sessions._tool_call_proposal_record import session_held_tool_call, session_proposes_call
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.idempotent_runs import (
    RunOnceMismatch,
    RunOnceSessionDeleted,
    session_was_deleted,
)
from cayu.sessions.records import (
    Session,
    SessionApprovalCheckpointPending,
    SessionStatus,
    SessionStatusConflict,
    SessionToolEffectPending,
)
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryRequest,
    SessionExecutionInProgress,
    _incomplete_recovery_claim_from_checkpoint,
)
from cayu.sessions.requests import ResumeRequest

if TYPE_CHECKING:
    from cayu.applications import CayuApp

_SETTLED_STATUSES = frozenset(
    {SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED}
)
# A task's own restart decides who continues a session attached to it.
_TASK_FIELDS = frozenset({"task_id", "task_worker_id", "task_lease_expires_at"})
# A resume needs a message. The proposal provider passes over it.
_TAKEOVER_MESSAGE = "Finish the proposed tool call."


async def run_tool_call_once(
    app: CayuApp,
    agent_name: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    session_id: str,
    fields: Mapping[str, Any],
) -> ToolCallProposalOutcome:
    if type(session_id) is not str or not session_id.strip():
        raise ValueError("session_id must be a non-blank string.")
    if attached := sorted(_TASK_FIELDS.intersection(fields)):
        raise ValueError(
            f"run_tool_call_once doesn't take {', '.join(attached)}: attach a call to a task "
            "with propose_tool_call, and let the task's recovery continue it."
        )
    session = await app.session_store.load(session_id)
    if session is None:
        await _refuse_deleted(app, session_id, tool_name)
        try:
            return await app.propose_tool_call(
                agent_name, tool_name, arguments, session_id=session_id, **fields
            )
        except ValueError:
            # Another caller may have created the session first; it has the call then.
            session = await app.session_store.load(session_id)
            if session is None:
                # That session may be deleted already.
                await _refuse_deleted(app, session_id, tool_name)
                raise
    if not session_proposes_call(
        session, agent_name=agent_name, tool_name=tool_name, arguments=arguments or {}
    ):
        raise RunOnceMismatch(
            session_id,
            "tool_call",
            f"Session {session_id!r} doesn't propose this call of {tool_name!r} by "
            f"{agent_name!r}. Use a different session id for a different call.",
        )
    held = fields.get("_held")
    if held is not None and session_held_tool_call(session) != held:
        raise RunOnceMismatch(
            session_id,
            "tool_call",
            f"Session {session_id!r} proposes this call without the hold it was asked with.",
        )
    outcome, stopped = await read_or_continue(app, session, fields)
    if stopped is not None:
        raise stopped
    return outcome


async def _refuse_deleted(app: CayuApp, session_id: str, tool_name: str) -> None:
    if await session_was_deleted(app, session_id):
        raise RunOnceSessionDeleted(
            session_id,
            f"Session {session_id!r} was deleted, so whether it made its call of {tool_name!r} "
            "is unknown; nothing was run. Use a new session id to make the call again.",
        )


async def read_or_continue(
    app: CayuApp, session: Session, fields: Mapping[str, Any]
) -> tuple[ToolCallProposalOutcome, Exception | None]:
    """Where the session's call stands, continued first when its owner is lost.

    For a call that isn't settled, the second value says why this process can't settle it:
    ``SessionExecutionInProgress`` while another one holds the session, or the refusal to
    continue it.
    """

    session_id = session.id
    refused = None
    if await _lost_its_owner(app, session):
        claimed = await _takeover_claimed(app, session_id)
        refused = await _take_over(app, session, fields)
        if refused is not None and claimed and not await _takeover_claimed(app, session_id):
            # That only fenced a takeover whose process died; now the call can continue.
            released = await app.session_store.load(session_id)
            if released is not None and await _lost_its_owner(app, released):
                refused = await _take_over(app, released, fields)
    outcome = await app.read_tool_call_proposal(session_id)
    if outcome is None:
        raise RunOnceSessionDeleted(
            session_id,
            f"Session {session_id!r} was deleted while its call was read, so what became of the "
            "call is unknown.",
        )
    if outcome.status is ToolCallProposalStatus.UNSETTLED:
        # A call that settled is read back even when its session can't continue, such as
        # one whose deadline passed. For any other the caller learns why it can't.
        current = await app.session_store.load(session_id)
        if current is not None and await _takeover_claimed(app, session_id):
            held = SessionExecutionInProgress(session_id, current.status)
            held.__cause__ = refused
            return outcome, held
        if refused is not None:
            return outcome, refused
        if current is not None and current.status not in _SETTLED_STATUSES:
            return outcome, SessionExecutionInProgress(session_id, current.status)
    return outcome, None


async def _lost_its_owner(app: CayuApp, session: Session) -> bool:
    """Whether the call may be left half done; ``resume`` refuses while an owner is alive.

    A session someone stopped is settled and stays as it is. One that recovery stopped,
    because the process running it died, is not until its call was continued.
    """

    if session.status in {SessionStatus.PENDING, SessionStatus.RUNNING}:
        return True
    if await recovery_stop_type(app, session) == _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED:
        return True
    return await _pending_approval_takeover(app, session)


async def _pending_approval_takeover(app: CayuApp, session: Session) -> bool:
    """Whether a takeover of an opted-in approved call stopped before dispatching its replay."""

    if session.status not in {SessionStatus.INTERRUPTING, SessionStatus.INTERRUPTED}:
        return False
    checkpoint = await app.session_store.load_checkpoint(session.id)
    approval = pending_approval_reader.pending_approval_from_checkpoint(checkpoint)
    if (
        approval is None
        or not approval.replay_after_worker_loss
        or pending_approval_reader.approval_resolution_intent_from_checkpoint(checkpoint) is None
    ):
        return False
    if session.status is SessionStatus.INTERRUPTING:
        return takeover_interrupts(checkpoint)
    async with _runtime_owned_store_access():
        return (
            await tool_call_replay.elected_approval_replay_round_id(
                app.session_store, session, checkpoint
            )
            is not None
        )


async def recovery_stop_type(app: CayuApp, session: Session) -> str | None:
    """How recovery stopped the session, or None when something else did, or nothing."""

    stop = await recorded_stop(app, session)
    return stop.get("interruption_type") if stop.get("recovered") is True else None


_UNREAD_CHECKPOINT: Any = object()


async def recorded_stop(
    app: CayuApp,
    session: Session,
    *,
    checkpoint: dict[str, Any] | None = _UNREAD_CHECKPOINT,
) -> dict[str, Any]:
    """What the session's latest stop recorded; empty when it isn't stopped."""

    if session.status not in {SessionStatus.INTERRUPTING, SessionStatus.INTERRUPTED}:
        return {}
    # The checkpoint holds the stop until its event is published.
    if checkpoint is _UNREAD_CHECKPOINT:
        if await page_reads.page_reads_are_bounded():
            loaded = await app.session_store.load_checkpoint(session.id) or {}
        else:
            fields = await app.session_store.load_checkpoint_fields(
                [session.id], (_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,)
            )
            loaded = fields.get(session.id) or {}
    else:
        loaded = checkpoint or {}
    stop = loaded.get(_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY)
    if stop is None and session.status is SessionStatus.INTERRUPTED:
        # Of a session the caller has read already.
        async with _runtime_owned_store_access():
            latest = await app.session_store.query_latest_events(
                [session.id], (EventType.SESSION_INTERRUPTED,)
            )
        if session.id in latest:
            stop = latest[session.id].event.payload
    return stop if type(stop) is dict else {}


async def _takeover_claimed(app: CayuApp, session_id: str) -> bool:
    """Whether a takeover holds the session, or held it when its process died."""

    checkpoint = await app.session_store.load_checkpoint(session_id)
    return _incomplete_recovery_claim_from_checkpoint(checkpoint) is not None


async def _take_over(app: CayuApp, session: Session, fields: Mapping[str, Any]) -> Exception | None:
    """Continue the call; return why its session refused to, if it did."""

    try:
        session = await _finish_dead_takeover(app, session)
        request = ResumeRequest(
            session_id=session.id,
            messages=[Message.text("user", _TAKEOVER_MESSAGE)],
            # Only the run that was read, so a process that lost this race starts no turn.
            expected_run_epoch=session.run_epoch,
            expected_session_instance_id=session.instance_id,
            **{name: value for name, value in fields.items() if name in ResumeRequest.model_fields},
        )
        request._synthetic_takeover_input = True
        async with aclosing(app.resume(request)) as stream:
            async for _ in stream:
                pass
    except (
        SessionApprovalCheckpointPending,
        SessionRunFenced,
        SessionStatusConflict,
        SessionToolEffectPending,
    ):
        # It waits for a person, or another process has it; its session says which.
        return None
    except Exception as exc:
        return exc
    return None


async def _finish_dead_takeover(app: CayuApp, session: Session) -> Session:
    """Release a session whose takeover died after its stop, still able to replay the call."""

    if session.status is not SessionStatus.INTERRUPTED:
        return session
    try:
        _require_released_predecessor(session, await app.session_store.load_checkpoint(session.id))
        return session
    except SessionRunFenced:
        owner = await app.session_store._inspect_session_execution_owner(session.id)
        if owner.state != "owner_lost" or owner.run_epoch != session.run_epoch:
            raise
    with _abandoned_execution(session, replays_tool_calls=True, finishes_takeover=True):
        await recover_unattended(
            app,
            IncompleteSessionRecoveryRequest(
                session_id=session.id, reason=ABANDONED_EXECUTION_RECOVERED
            ),
        )
    return await app.session_store.load(session.id) or session
