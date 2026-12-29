"""Whether a worker may still copy its bound workspace back to the source.

The checkpoint holds one record of a session's copy-back. A completion marker says that it
is owed, and by which bind. Clearing the marker leaves in its place how that
copy-back ended: made, or given up. Recovery takes the session over by raising the run
epoch, makes the same copy-back and settles it. From then on the source belongs to whoever
runs the session next, so a copy-back by the first worker would put old files over newer
ones. A recovery that failed leaves the marker and gives the session up; then it is owed
again.

What a process remembers only names the record to look for. What the store says decides, and
if it says nothing, nothing is written.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from collections.abc import AsyncIterator, Coroutine, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar

from cayu.environments._completed_turn_copy_back import (
    completed_turn_copy_back,
    note_workspace_saved,
)
from cayu.environments._copy_back_attempt import copy_back_attempt
from cayu.environments._copy_back_guard import CopyBackGuard, CopyBackSettled, copy_back_guard
from cayu.environments._finalization_disposal import finalization_disposal_checkpoint
from cayu.sessions._checkpoint_preservation import _invocation_lifecycle_authority_read_scope
from cayu.sessions._completion_finalization import (
    DISCARD_KEY,
    DISCARDED_TURN_KEY,
    SETTLED_COPY_BACK_CHECKPOINT_KEY,
    marker_bind_id,
    pending_completion_finalization_from_checkpoint,
    settled_by_ended_marker,
)
from cayu.sessions._invocation_scope import _observing_past_run_fence
from cayu.sessions.checkpoints import ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.recovery import _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY
from cayu.sessions.store import SessionStore

if TYPE_CHECKING:
    from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
    from cayu.runtime._invocation_lifecycle import InvocationBinding, InvocationContext

logger = logging.getLogger(__name__)
_ResultT = TypeVar("_ResultT")


class CopyBackUnconfirmed(RuntimeError):
    """Nothing shows whether this copy-back is still owed, so its files are kept."""


@dataclass
class CopyBackClaim:
    """One retained binding's right to copy back, kept with its cleanup owner."""

    # Whether a marker was stored for this copy-back, which removed any record before it.
    recorded: bool = False
    # The bind that the checkpoint names until then, so that a lost worker's files are found.
    unsaved_bind: str | None = None
    # It was made or given up by somebody else, so nothing of it is left to record or clear.
    settled: bool = False
    # The last attempt was refused because nothing showed whether it is still owed.
    kept: bool = False
    # This process's next run of the session, which binds only after this is settled.
    next_run: InvocationBinding | None = None
    # The epoch at which the last check found it owed. The rest of the cleanup holds to it.
    owed_in_epoch: int | None = None
    # Whether an aborted setup durably recorded (or confirmed unneeded) its copy-back.
    abort_recorded: bool = False


@dataclass
class _Observed:
    """What one transaction said about the session."""

    session: Session
    marker: dict[str, Any] | None
    settled: Any
    interaction_id: str | None
    recovering: bool
    # The turn whose files a person gave up although no worker had recorded them as owed.
    discarded_turn: str | None


def note_marker_recorded(owner: Any, marker: dict[str, Any]) -> CopyBackClaim | None:
    if owner is None or own_marker(marker, owner) is None:
        return None
    owner.copy_back_claim.recorded = True
    return owner.copy_back_claim


def cleanup_run_epoch(owner: Any, context: InvocationContext) -> int:
    """The run epoch in which ``owner`` may copy, and remove its sandbox.

    It is that of its own run, of this process's next one, or of a recovery that gave the
    session up. A session at any other epoch belongs to somebody else.
    """

    epoch = context.binding.run_epoch
    if owner is None:
        return epoch
    claim = owner.copy_back_claim
    if claim.next_run is not None:
        epoch = max(epoch, claim.next_run.run_epoch)
    return max(epoch, claim.owed_in_epoch or 0)


def next_turn_runs(owner: Any, session: Session) -> bool:
    """Whether ``session`` runs this process's next turn, which waits for ``owner``."""

    next_run = None if owner is None else owner.copy_back_claim.next_run
    return next_run is not None and session.run_epoch == next_run.run_epoch


def owes_copy_back(lifecycles: Iterable[EnvironmentLifecycle], session_id: str) -> bool:
    """Whether one of ``lifecycles`` keeps a failed copy-back of the session to try it again.

    It is owed from the first try until one succeeds or somebody else settles it, so also
    between two tries, when nothing runs.
    """

    owners = [lifecycle._active_environment_setups.get(session_id) for lifecycle in lifecycles]
    return any(
        owner is not None
        and owner.cleanup_requires_finalize_retry
        and not owner.copy_back_claim.settled
        for owner in owners
    )


def had_marker(owner: Any) -> bool:
    """Whether a marker was stored for ``owner``'s copy-back, however it ended since."""

    return owner is not None and owner.copy_back_claim.recorded


def own_marker(marker: dict[str, Any] | None, owner: Any) -> dict[str, Any] | None:
    """``marker`` if it is ``owner``'s, and not one that a later run stored."""

    bind_id = owner.registered_environment.bind_id
    return marker if marker is not None and marker_bind_id(marker) == bind_id else None


async def _observe(store: SessionStore, session_id: str) -> _Observed:
    found: list[_Observed] = []

    def observe(session: Session, checkpoint: dict[str, Any] | None, _now: datetime) -> None:
        state = checkpoint or {}
        marker = pending_completion_finalization_from_checkpoint(checkpoint)
        # A marker that is only kept for its task owes no copy: it says how that ended.
        ended = settled_by_ended_marker(marker)
        active = state.get(ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY)
        # The marker says it while the sandbox is being removed, and the settled record after.
        discard = (
            state.get(SETTLED_COPY_BACK_CHECKPOINT_KEY)
            if marker is None
            else marker.get(DISCARD_KEY)
        )
        found.append(
            _Observed(
                session=session,
                marker=None if ended is not None else marker,
                settled=ended or state.get(SETTLED_COPY_BACK_CHECKPOINT_KEY),
                interaction_id=active.get("interaction_id") if type(active) is dict else None,
                recovering=_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY in state,
                discarded_turn=(discard.get(DISCARDED_TURN_KEY) if type(discard) is dict else None),
            )
        )

    # One transaction reads both and writes nothing. The transform without the store's time
    # would count as activity, which keeps a sweep from recovering the session.
    with _observing_past_run_fence(session_id), _invocation_lifecycle_authority_read_scope():
        await store.transform_checkpoint_with_store_time(session_id, observe)
    [observed] = found
    return observed


def _let_go(claim: CopyBackClaim, message: str, *args: object) -> CopyBackSettled:
    claim.kept = False
    claim.settled = True
    logger.warning(message, *args)
    return CopyBackSettled("This copy-back is settled.")


async def _require_owed(store: SessionStore, session_id: str, owner: Any) -> None:
    claim: CopyBackClaim = owner.copy_back_claim
    if claim.settled:
        raise CopyBackSettled("This copy-back is settled.")
    binding = owner.invocation_context.binding
    runs = [binding] if claim.next_run is None else [binding, claim.next_run]
    environment = owner.registered_environment.spec.name
    bound = owner.registered_environment.bound_workspace
    place = "its sandbox" if bound is None or bound.workspace is None else bound.workspace.id
    first_refusal = not claim.kept
    claim.kept = True
    try:
        now = await _observe(store, session_id)
    except Exception as error:
        reason, cause = "the session could not be read", error
    else:
        cause = None
        session = now.session
        same_session = session.instance_id == binding.session_instance_id
        mine = same_session and session.run_epoch in {run.run_epoch for run in runs}
        # A turn that waited for this, and ended before it could bind, changed nothing.
        same_turn = now.interaction_id in {run.interaction_id for run in runs}
        owned = same_session and own_marker(now.marker, owner) is not None
        running = session.status is SessionStatus.RUNNING
        if owned:
            claim.recorded = True
            if mine or (same_turn and not running and not now.recovering):
                claim.kept = False
                claim.owed_in_epoch = session.run_epoch
                return
            reason = "it moved on, and a recovery of the session has to save it"
        elif (
            same_session
            and type(now.settled) is dict
            and (
                now.settled.get("bind_id") == owner.registered_environment.bind_id
                # Only this worker's own bind can be meant: no other of its turn follows.
                or (now.discarded_turn is not None and now.discarded_turn == binding.interaction_id)
            )
        ):
            if now.settled.get("copied") is True and mine:
                # A recovery that finds the copy made may say that the turn is saved.
                note_workspace_saved()
            raise _let_go(
                claim,
                "Session %s: another worker settled the workspace of environment %r. This "
                "worker's copy may be older and is released without being copied back.",
                session_id,
                environment,
            )
        elif session.run_epoch == binding.run_epoch and same_session and not claim.recorded:
            # No marker was ever stored: the run itself still owes it.
            claim.kept = False
            return
        elif (
            not same_session
            or (running and not now.recovering)
            or now.interaction_id != binding.interaction_id
            # Storing a marker removes the record before it, so this one is of a later turn.
            or (claim.recorded and (now.marker or now.settled) is not None)
        ):
            raise _let_go(
                claim,
                "Session %s went on without this worker, and nothing says that the files it had "
                "for environment %r were saved. They are not copied back now. What is left of "
                "them is in %s until that is used again or removed.",
                session_id,
                environment,
                place,
            )
        elif claim.recorded:
            # Also how a worker of an earlier version leaves a session.
            reason = "its record is gone, and nothing says that these files were saved"
        else:
            reason = (
                "another worker took the session over and nothing says that it saved these files"
            )
    message = (
        f"Session {session_id} may not copy the workspace of environment {environment!r} "
        f"back: {reason}. Its files stay in {place}."
    )
    if first_refusal:
        logger.warning("%s", message)
    raise CopyBackUnconfirmed(message) from cause


async def finish_disposal(store: SessionStore, session_id: str, owner: Any) -> Any:
    """Finish the bookkeeping of ``owner``'s removed sandbox, unless the session went on."""

    try:
        return await owner.pending_disposal_retirement()
    except Exception:
        # The files are saved and the sandbox is gone. Whoever has the session now retires
        # the allocation, and may have another one by now.
        epoch = cleanup_run_epoch(owner, owner.invocation_context)
        with contextlib.suppress(CopyBackSettled, CopyBackUnconfirmed):
            await _require_owed(store, session_id, owner)
        if not owner.copy_back_claim.settled:
            if cleanup_run_epoch(owner, owner.invocation_context) == epoch:
                raise
            return await owner.pending_disposal_retirement()
    owner.pending_disposal_retirement = None
    owner.cleanup_requires_finalize_retry = False
    return None


@contextlib.asynccontextmanager
async def claiming_copy_back(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    owner: Any,
) -> AsyncIterator[None]:
    """Finalize ``owner``'s binding inside. It writes nothing if the copy-back is settled."""

    if owner is None or owner.invocation_context is None:
        # Nothing names the invocation, so there is nothing to compare the session with.
        yield
        return
    claims = lifecycle.workspace_claims
    guard = CopyBackGuard(
        lambda: _require_owed(lifecycle._session_store, session_id, owner),
        on_after_settlement=lambda cleanup: claims.defer_after_settlement(session_id, cleanup),
    )
    token = copy_back_guard.set(guard)
    try:
        yield
    finally:
        copy_back_guard.reset(token)


def start_apart_from_session(
    work: Coroutine[Any, Any, _ResultT], *, name: str | None = None
) -> asyncio.Task[_ResultT]:
    """Start ``work`` that a session's finalization can set off, but that isn't the session's.

    A task inherits context variables. What this one finalizes may be copied back long after
    that session ended, and the answers about the session's own copy-back don't apply to it.
    """

    context = contextvars.copy_context()
    context.run(copy_back_guard.set, None)
    context.run(completed_turn_copy_back.set, None)
    context.run(finalization_disposal_checkpoint.set, None)
    context.run(copy_back_attempt.set, None)
    return asyncio.get_running_loop().create_task(work, name=name, context=context)


async def _settled_attempt(owner: Any) -> None:
    task = owner.cleanup_settlement_task
    # One that is done may be from an event loop that is closed, and can't be waited for.
    if task is not None and not task.done():
        await asyncio.wait({task})


async def settle_before_next_turn(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    invocation_context: InvocationContext | None,
) -> None:
    """Copy back, or let go of, what this process still keeps of the session's earlier turn.

    The next turn has the session and hasn't bound its workspace yet, so an owed copy-back is
    made first. The wait lasts as long as the sandbox and the source need; stopping the turn
    ends the wait and leaves the cleanup running.
    """

    owner = lifecycle._active_environment_setups.get(session_id)
    if owner is None or invocation_context is None or not owner.cleanup_started:
        return
    # An attempt under way may have asked the store before this turn began.
    await _settled_attempt(owner)
    owner.copy_back_claim.next_run = invocation_context.binding
    await lifecycle._settle_retained_environment_cleanups(only={session_id})
    await _settled_attempt(owner)


async def settle_kept_here(
    lifecycle: EnvironmentLifecycle, session: Session
) -> BaseException | None:
    """Let the cleanup that this process still keeps of the session's last run try again.

    It owns no turn, so the session stays free meanwhile. Whoever waits here can be stopped,
    and the cleanup goes on. Returns why it failed again, if it is still this process's to
    make: a recovery would only repeat the same cleanup, under a new claim.
    """

    owner = lifecycle._active_environment_setups.get(session.id)
    if owner is None or not owner.cleanup_started:
        return None
    await _settled_attempt(owner)
    tries_again = owner.cleanup_ready_for_retry
    await lifecycle._settle_retained_environment_cleanups(only={session.id})
    await _settled_attempt(owner)
    if not lifecycle._has_retained_environment_cleanup(session.id):
        # The run lets go of the session right after its cleanup, in a task of its own.
        releases = lifecycle._deferred_run_fence_release_tasks.items()
        ending = {task for key, task in releases if key[0] == session.id and not task.done()}
        if ending:
            await asyncio.wait(ending)
        return None
    if (
        not tries_again
        or owner.cleanup_error is None
        or owner.invocation_context is None
        or lifecycle._active_environment_setups.get(session.id) is not owner
    ):
        return None
    try:
        # It may have failed before it asked the store.
        await _require_owed(lifecycle._session_store, session.id, owner)
    except (CopyBackSettled, CopyBackUnconfirmed):
        return None
    return owner.cleanup_error
