"""Say so when a decision is refused because the run that asked for it hasn't let go yet.

An approval or a question can be read as soon as it is stored. Its run then still has to
pause: it stores the pause, copies its workspace back and releases the session. A decision
that arrives meanwhile goes its usual way, and succeeds if the run lets go in time. If it is
refused, wherever that happens, the caller gets one error, and only for a call that can
work once the run has let go.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from functools import wraps
from typing import TYPE_CHECKING, Any

from cayu.approvals.tools import ToolApprovalRequest
from cayu.approvals.user_input import (
    UserInputResponse,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.events import Event
from cayu.runtime._delegated_event_stream import _close_delegated_event_stream
from cayu.runtime._failure_ownership import live_run_holds
from cayu.sessions._pending_approval_reader import (
    approval_resolution_intent_from_checkpoint,
    pending_approval_from_checkpoint,
)
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    SessionExecutionInProgress,
    SessionOwesFiles,
    SessionRunEnding,
)
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskClaimLost, TaskStatus

if TYPE_CHECKING:
    from cayu.applications import CayuApp

# In these a run still pauses, or has paused. A stop goes through ``interrupting`` and takes
# the request away there; a session in any other status waits for no decision.
_PAUSING = frozenset({SessionStatus.RUNNING, SessionStatus.INTERRUPTED})


def says_early(
    entrance: Callable[..., AsyncGenerator[Event, None]],
) -> Callable[..., AsyncGenerator[Event, None]]:
    """Let ``entrance`` raise ``SessionRunEnding`` for a decision that came too early.

    The original refusal is its cause. Reads the session's owner once, and more only while
    the run that may have asked still holds the session. A look at the store that fails
    changes nothing: the entrance's own answer is the one to report.
    """

    @wraps(entrance)
    async def stream(
        app: CayuApp, decision: Any, *args: Any, **options: Any
    ) -> AsyncGenerator[Event, None]:
        asking = await _asking_run(app, decision.session_id)
        started = False
        try:
            async with _close_delegated_event_stream(
                entrance(app, decision, *args, **options), capture_run_fences=False
            ) as owned:
                async for event in owned:
                    started = True
                    yield event
        except SessionOwesFiles:
            # The asking run is over and its files couldn't be saved. Waiting won't help.
            raise
        except (SessionStatusConflict, TaskClaimLost) as refusal:
            if started or asking is None:
                raise
            early = await _still_waited_for(app, asking, decision)
            if early is None:
                if isinstance(refusal, SessionRunEnding) and not await _is_open(app, decision):
                    # Saving the files came too early, but nobody asked for this decision.
                    raise SessionExecutionInProgress(
                        decision.session_id, refusal.status
                    ) from refusal
                raise
            raise early from refusal

    return stream


async def _asking_run(app: CayuApp, session_id: str) -> Session | None:
    """The session, if the run that may have asked still holds it."""

    store = app._runtime_session_store
    if not store.supports_session_execution:
        return None
    try:
        if (await store._inspect_session_execution_owner(session_id)).state != "executing":
            return None
        session = await store.load(session_id)
        if session is None or not await _holds(app, session):
            return None
        return session
    except Exception:  # For example a session that doesn't exist.
        return None


async def _holds(app: CayuApp, session: Session) -> bool:
    return await live_run_holds(
        app._runtime_session_store, session, environment_lifecycle=app._environment_lifecycle
    )


async def _still_waited_for(
    app: CayuApp,
    asking: Session,
    decision: ToolApprovalRequest | UserInputResponse,
) -> SessionRunEnding | None:
    """The error for ``decision`` if it will be possible once the asking run has let go.

    That takes all of these, read together; anything else keeps the refusal as it is:
    the session pauses or has paused, exactly this request is open and undecided, the
    asking run still has the session or nobody has, and the session's task accepts the call
    then, or a worker has it whose own authority or handoff the call needs.
    """

    try:
        return await _early_error(app, asking, decision)
    except Exception:  # The refusal is the error to report.
        return None


async def _early_error(
    app: CayuApp,
    asking: Session,
    decision: ToolApprovalRequest | UserInputResponse,
) -> SessionRunEnding | None:
    store = app._runtime_session_store
    session = await store.load(asking.id)
    while session is not None and session.instance_id == asking.instance_id:
        checkpoint = await store.load_checkpoint(session.id)
        now = await store.load(session.id)
        if now is None or (now.run_epoch, now.status) != (session.run_epoch, session.status):
            session = now  # The checkpoint may belong to either: read them again.
            continue
        if now.status not in _PAUSING or not _is_waited_for(app, now, checkpoint, decision):
            return None
        if now.run_epoch != asking.run_epoch and await _holds(app, now):
            return None  # Somebody else has the session now.
        return await _with_task_advice(app, now, decision)
    return None


async def _with_task_advice(
    app: CayuApp,
    session: Session,
    decision: ToolApprovalRequest | UserInputResponse,
) -> SessionRunEnding | None:
    """The error with what the session's task needs; ``None`` if waiting won't make it accept."""

    store, tasks = app.task_store, []
    if store is not None:
        tasks = await store.list_tasks(
            TaskQuery(status=TaskStatus.RUNNING, session_id=session.id, limit=2)
        )
    if (
        store is not None
        and len(tasks) == 1
        and (tasks[0].worker_id or tasks[0].interrupted_handoff_id)
    ):
        # Nothing stored says whether that worker hands the task off under a new id once the
        # run has let go, or keeps it. So the error names both and promises neither.
        [task] = tasks
        named = decision.task_worker_id, decision.task_handoff_id
        if (
            task.session_instance_id != session.instance_id
            or not store.supports_interrupted_task_handoffs
            or named not in {(None, None), (task.worker_id, task.interrupted_handoff_id)}
        ):
            return None
        return SessionRunEnding(session.id, session.status, task="worker")
    # What the call itself asks of the task. It raises for one that never passes.
    await app._session_tasks.linked_continuation_task_id(
        session_id=session.id,
        task_worker_id=decision.task_worker_id,
        task_handoff_id=decision.task_handoff_id,
    )
    return SessionRunEnding(session.id, session.status, task="run" if tasks else None)


async def _is_open(app: CayuApp, decision: ToolApprovalRequest | UserInputResponse) -> bool:
    """Whether ``decision`` names the open request, also one that is decided but not finished.

    A look that fails says yes, so that the refusal stays as it is.
    """

    redactor = app._secret_redactor
    try:
        store = app._runtime_session_store
        session = await store.load(decision.session_id)
        checkpoint = await store.load_checkpoint(decision.session_id)
        if session is None:
            return False
        if isinstance(decision, UserInputResponse):
            requests = user_input_lifecycle_authority_from_checkpoint(
                checkpoint,
                redactor=redactor,
                current_run_epoch=session.run_epoch,
                runtime_session=session,
            )
            return any(one is not None and one.input_id == decision.input_id for one in requests)
        approval = pending_approval_from_checkpoint(checkpoint, redactor=redactor)
        return approval is not None and _names(decision, approval)
    except Exception:
        return True


def _names(decision: ToolApprovalRequest, approval: Any) -> bool:
    return (approval.approval_id, approval.tool_round_id, approval.tool_call_id) == (
        decision.approval_id,
        decision.tool_round_id,
        decision.tool_call_id,
    )


def _is_waited_for(
    app: CayuApp,
    session: Session,
    checkpoint: dict[str, Any] | None,
    decision: ToolApprovalRequest | UserInputResponse,
) -> bool:
    redactor = app._secret_redactor
    if isinstance(decision, UserInputResponse):
        question, answered = user_input_lifecycle_authority_from_checkpoint(
            checkpoint,
            redactor=redactor,
            current_run_epoch=session.run_epoch,
            runtime_session=session,
        )
        return question is not None and answered is None and question.input_id == decision.input_id
    approval = pending_approval_from_checkpoint(checkpoint, redactor=redactor)
    return (
        approval is not None
        and _names(decision, approval)
        and approval_resolution_intent_from_checkpoint(checkpoint, redactor=redactor) is None
    )
