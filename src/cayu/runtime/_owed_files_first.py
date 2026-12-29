"""Save the files that a session's last turn left behind before anything goes on from it.

An approval, a denial, an answer, a wake, a new message or a round recovered by hand would
bind the workspace afresh and delete them. The stores refuse that. This tries the recovery
first, so that a person is only asked when it fails.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from cayu.environments.rebuild import EnvironmentRebuildMismatch
from cayu.events import Event
from cayu.runtime._abandoned_session_recovery import require_recovered_run, saving_owed_files
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions._completion_finalization import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    UNSAVED_BIND_CHECKPOINT_KEY,
    lost_run_owes_files,
    owed_marker,
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions._paired_writes import OWED_OUTCOME_STATUSES
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
    SessionOwesFiles,
    SessionRunEnding,
)
from cayu.sessions.store import SessionStore
from cayu.tasks.contracts import TaskCompletionDecisionRequired
from cayu.workspaces.observation_recovery import is_workspace_observation_recovery_rejected

_REFUSALS = (
    EnvironmentRebuildMismatch,
    ExecutionProfileMismatchError,
    KeyError,
    SessionRunFenced,
    SessionStatusConflict,
    TaskCompletionDecisionRequired,
)
SAVES_OWED_FILES = "continuation_saves_owed_files"


async def recover_or_say_what_is_owed(
    store: SessionStore,
    session: Session,
    recover: Callable[
        [IncompleteSessionRecoveryRequest], Awaitable[IncompleteSessionRecoveryResult]
    ],
    *,
    reason: str,
) -> IncompleteSessionRecoveryResult:
    """Recover the run of ``session`` for a continuation, which can't go on if that fails.

    With files still owed, the failure of an environment or a store says nothing to whoever
    asked for the continuation. ``SessionOwesFiles`` does, with that failure as its cause. A
    refusal that has a type of its own is left as it is.
    """

    failure: Exception | None = None
    try:
        result = await recover(
            IncompleteSessionRecoveryRequest(
                session_id=session.id,
                inactive_for_seconds=0,
                reason=reason,
                metadata={"previous_run_epoch": session.run_epoch},
            )
        )
        if IncompleteSessionRecoveryAction.FAILED not in result.actions:
            return result
    except _REFUSALS:
        raise
    except Exception as error:
        # A denied access has an error type of its own. The plain one is a file's.
        denied = isinstance(error, PermissionError) and type(error) is not PermissionError
        if denied or is_workspace_observation_recovery_rejected(error):
            raise
        failure = error
    if await owed_marker(store, session.id) is not None:
        current = await store.load(session.id)
        raise SessionOwesFiles(
            session.id, session.status if current is None else current.status
        ) from failure
    if failure is not None:
        raise failure
    return result


async def save_owed_files(
    *,
    store: SessionStore,
    session: Session,
    recover: Callable[
        [IncompleteSessionRecoveryRequest], Awaitable[IncompleteSessionRecoveryResult]
    ],
    settle_kept_here: Callable[[], Awaitable[BaseException | None]],
    retain_recovery_run_epoch: Callable[[int], None] | None = None,
) -> tuple[Event, ...]:
    """Recover ``session`` if its ended turn still owes files. Returns what that recorded.

    ``SessionOwesFiles`` says that the recovery failed, and ``SessionRunEnding`` that a live
    owner or another recovery still has the session, so that the call is only too early.
    """

    if session.status not in OWED_OUTCOME_STATUSES or session.environment_name is None:
        return ()
    if await owed_marker(store, session.id) is None:
        return ()
    # This process may still keep what the turn left. Its own cleanup then goes first: a
    # recovery would hold the session until a sandbox that hangs answers.
    failure = await settle_kept_here()
    fields = await store.load_checkpoint_fields(
        [session.id],
        [PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY, UNSAVED_BIND_CHECKPOINT_KEY],
    )
    checkpoint = fields.get(session.id)
    if pending_completion_finalization_from_checkpoint(
        checkpoint
    ) is None and not lost_run_owes_files(session.status, checkpoint):
        current = await require_recovered_run(store, session, session.run_epoch)
        if retain_recovery_run_epoch is not None:
            retain_recovery_run_epoch(current.run_epoch)
        return ()
    if failure is not None:
        raise SessionOwesFiles(session.id, session.status) from failure
    claimed: list[int] = []
    with saving_owed_files(session, claimed.append):
        result = await recover_or_say_what_is_owed(store, session, recover, reason=SAVES_OWED_FILES)
    if await owed_marker(store, session.id) is not None:
        # Its last run, or another recovery, still works on it.
        raise SessionRunEnding(session.id, session.status)
    if claimed and retain_recovery_run_epoch is not None:
        current = await require_recovered_run(store, session, claimed[-1])
        retain_recovery_run_epoch(current.run_epoch)
    return tuple(result.events)
