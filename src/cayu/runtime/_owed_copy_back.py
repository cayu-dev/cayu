"""What a completed turn's copy-back leaves to a stop or a recovery that follows it."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cayu._validation import copy_durable_record, copy_json_value
from cayu.events import EventType
from cayu.runtime._binding_cleanup import (
    binding_finalize_explicit_cancellation,
    binding_finalize_fatal_signal,
)
from cayu.runtime._copy_back_claim import next_turn_runs
from cayu.runtime._environment_allocation import _factory_reconnect_state_from_checkpoint
from cayu.runtime._environment_egress_parking import parks_for_egress_adoption
from cayu.runtime._stopped_turn_copy_back import (
    copied_back_outcome,
    copy_back_is_done,
    latest_binding_event,
    owes_completed_copy_back,
    owes_failed_finalization,
    record_finished_copy_back,
)
from cayu.sessions._completion_finalization import (
    COPY_BACK_ENDED_KEY,
    DISCARD_KEY,
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    checkpoint_with_owed_copy_back,
    checkpoint_with_settled_copy_back,
    fails_its_task,
    pending_completion_finalization_from_checkpoint,
    same_completion_marker,
    settled_by_ended_marker,
)
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalOutcome,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES

if TYPE_CHECKING:
    from cayu.execution_profiles import ExecutionProfileIdentity
    from cayu.runtime._environment_lifecycle import (
        EnvironmentLifecycle,
        _ActiveEnvironmentSetup,
    )
    from cayu.runtime._runtime_records import RegisteredEnvironment
    from cayu.sessions.records import CheckpointTransform, Session
    from cayu.sessions.store import SessionStore

logger = logging.getLogger(__name__)

GO_ON_WITHOUT_FILES = (
    "If its sandbox is gone for good, give those files up: "
    "CayuApp.discard_session_sandbox(session_id, reason=...), or `cayu session discard-sandbox`."
)


def still_has_files_to_copy(marker: dict[str, Any] | None) -> bool:
    """Whether recovering ``marker`` copies files, and doesn't only finish what comes after."""

    return (
        marker is not None
        and settled_by_ended_marker(marker) is None
        # Stored once only the sandbox is left to dispose of.
        and marker.get("disposal_state") is None
    )


async def way_on_after_failed_recovery(store: SessionStore, session_id: str) -> str:
    """What to add to a failed recovery's error while the session still owes its files."""

    try:
        marker = pending_completion_finalization_from_checkpoint(
            await store.load_checkpoint(session_id)
        )
    except Exception:
        return ""  # The failure itself is what has to be reported.
    if not still_has_files_to_copy(marker):
        return ""
    return f"The session still has to copy its workspace back. {GO_ON_WITHOUT_FILES}"


async def completed_turn_marker(
    store: SessionStore, session_id: str, registered_environment: RegisteredEnvironment
) -> dict[str, Any] | None:
    """The marker of the copy-back that a completed turn still owes from this binding."""

    marker = pending_completion_finalization_from_checkpoint(
        await store.load_checkpoint(session_id)
    )
    return marker if owes_completed_copy_back(marker, registered_environment) else None


async def decided_outcome(
    store: SessionStore, session_id: str, registered_environment: RegisteredEnvironment
) -> str:
    """The outcome that a cut-short run already had for this binding, or ``interrupted``."""

    marker = pending_completion_finalization_from_checkpoint(
        await store.load_checkpoint(session_id)
    )
    if owes_completed_copy_back(marker, registered_environment):
        return "completed"
    return "failed" if owes_failed_finalization(marker, registered_environment) else "interrupted"


async def failed_run_marker(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    registered_environment: RegisteredEnvironment | None,
    execution_profile: ExecutionProfileIdentity,
) -> dict[str, Any] | None:
    """The marker of a failing run's bound workspace, until its finalization begins.

    Nothing else would tell recovery that the sandbox is there. A sandbox that is kept on purpose
    gets no marker. Neither does one that no other process can reattach to: recovery could
    never finish that marker, nor end the session.
    """

    owner = lifecycle._active_environment_setups.get(session_id)
    environment = registered_environment if owner is None else owner.registered_environment
    if (
        environment is None
        or environment.bound_workspace is None
        or environment.environment.binding is None
        or environment.preserve_factory_allocation
        or parks_for_egress_adoption(lifecycle, environment, execution_profile)
        or (owner is not None and owner.cleanup_started)
    ):
        return None
    binding, bound = environment.environment.binding, environment.bound_workspace
    try:
        if not binding._completion_requires_successful_finalization(bound):
            return None
        if not await another_process_can_finish(lifecycle, session_id, environment):
            return None
        return lifecycle._completion_finalization_marker(
            registered_environment=environment,
            execution_profile=execution_profile,
            task_id=None,
            outcome="failed",
        )
    except Exception as error:
        # The failure itself must still be stored. The finalization that follows it
        # reads the binding again and reports what is wrong with it.
        logger.warning(
            "Session %s fails without a record of its bound workspace (%s).",
            session_id,
            type(error).__name__,
        )
        return None


def stores_marker(
    marker: dict[str, Any] | None, stored: list[dict[str, Any]]
) -> CheckpointTransform | None:
    """Store ``marker`` in the write that ends the session, unless one is owed already.

    The last of ``stored`` is the marker that the session then has. It is only to be noted
    once that write is made.
    """

    if marker is None:
        return None

    def store_marker(_: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any]:
        copied = {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
        owed = pending_completion_finalization_from_checkpoint(copied)
        if owed is None:
            owed = copy_json_value(marker, "pending completion finalization")
            checkpoint_with_owed_copy_back(copied, owed)
        stored.append(owed)
        return copied

    return store_marker


async def another_process_can_finish(
    lifecycle: EnvironmentLifecycle, session_id: str, environment: RegisteredEnvironment
) -> bool:
    """Whether what is stored is enough to reattach to the environment and finalize it."""

    binding, bound = environment.environment.binding, environment.bound_workspace
    if binding is None or bound is None or not binding._recovers_completion_finalization(bound):
        return False
    if not environment.factory_backed:
        return True
    # A factory that stored nothing to reconnect with would make another environment.
    reconnect_metadata, owner = _factory_reconnect_state_from_checkpoint(
        await lifecycle._session_store.load_checkpoint(session_id),
        environment_name=environment.spec.name,
    )
    return owner == session_id and bool(reconnect_metadata)


def marks_end(environment: RegisteredEnvironment, outcome: str) -> bool:
    """Whether a finalization that begins for ``outcome`` stores a marker of itself.

    A stopped turn's marker also keeps the next turn from going on without its files. A
    failed run has reported its end, so its marker only serves whoever can finish it.
    """

    binding, bound = environment.environment.binding, environment.bound_workspace
    return outcome != "failed" or (
        binding is not None
        and bound is not None
        and binding._recovers_completion_finalization(bound)
    )


async def refresh_failed_copy_back(
    lifecycle: EnvironmentLifecycle,
    session: Session,
    registered_environment: RegisteredEnvironment,
    execution_profile: ExecutionProfileIdentity,
    task_id: str | None,
) -> None:
    """Keep in the marker how far a failed copy-back came, for whoever repeats it.

    Another session's sweep may have repeated it in this process already. The marker is then
    that retry's to clear, one that it has cleared must not come back, and a binding that it
    has given up can no longer be read.
    """

    ends = lifecycle._retained_environment_ends
    owner = lifecycle._active_environment_setups.get(session.id)
    if (
        owner is None
        or owner.pending_completion_marker_clear is not None
        or ends.attempting(session.id)
    ):
        return
    try:
        async with ends.attempt(session.id):
            await lifecycle.checkpoint_completion_finalization(
                session=session,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                task_id=task_id,
                refresh=True,
            )
    finally:
        # Whoever found the owner held waits for this.
        lifecycle._signal_environment_cleanup_state_changed(session.id)


async def clear_finished_copy_back(
    lifecycle: EnvironmentLifecycle, session_id: str, owner: _ActiveEnvironmentSetup
) -> None:
    """Let a stop clear the marker that the completion it has beaten would have."""

    # If a write fails, the retained cleanup repeats it and not the copy-back.
    owner.pending_completion_marker_clear = marker = await completed_turn_marker(
        lifecycle._session_store, session_id, owner.registered_environment
    )
    if marker is not None:
        owner.unrecorded_copy_back = marker["binding_generation_id"]
        # The finalization stores this event itself, unless that write failed. Without it
        # nothing proves the save once the marker is gone.
        await record_finished_copy_back(
            lifecycle,
            session_id,
            binding_generation_id=marker["binding_generation_id"],
            outcome=copied_back_outcome(marker),
            registered_environment=owner.registered_environment,
            invocation_context=owner.invocation_context,
            execution_profile=owner.execution_profile,
            released=False,
        )
        owner.unrecorded_copy_back = None
        await lifecycle.clear_completion_finalization(session_id=session_id, expected_marker=marker)
        owner.pending_completion_marker_clear = None


async def settle_ended_marker(
    lifecycle: EnvironmentLifecycle, session_id: str, marker: dict[str, Any], *, saved: bool
) -> None:
    """Clear the marker of a copy-back that has ended, unless it alone still names a task.

    A failed copy-back fails its session first and then the linked task. Until the task's
    failure is stored, only the marker says that it is owed, so the marker stays for it. The
    publication of that failure then clears it, and if that was lost, recovery does.
    """

    owner = lifecycle._active_environment_setups.get(session_id)
    context = None if owner is None else owner.invocation_context
    task_id = marker.get("task_id")
    if (
        marker["outcome"] != "completed"
        or task_id is None
        # A governed task is settled by its own verified owner.
        or (context is not None and context.work_attempt is not None)
    ):
        await lifecycle.clear_completion_finalization(
            session_id=session_id, expected_marker=marker, copied=saved
        )
        return
    expected = {key: value for key, value in marker.items() if key != COPY_BACK_ENDED_KEY}
    kept: dict[str, Any] | None = None

    def settle(session: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
        nonlocal kept
        kept = None
        current = pending_completion_finalization_from_checkpoint(checkpoint)
        if current is None:
            return checkpoint
        # An earlier attempt can have stored this without its acknowledgement.
        ended = current.pop(COPY_BACK_ENDED_KEY, "saved" if saved else "lost")
        if not same_completion_marker(current, expected):
            raise RuntimeError("Completion finalization marker changed before cleanup.")
        copied = copy_durable_record(checkpoint, "checkpoint")
        if fails_its_task(current, session.status, next_turn_runs=next_turn_runs(owner, session)):
            kept = {**current, COPY_BACK_ENDED_KEY: ended}
            copied[PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY] = kept
        else:
            checkpoint_with_settled_copy_back(copied, current, copied=ended == "saved")
        return copied

    store = lifecycle._session_store
    await store.transform_checkpoint(session_id, settle)
    if kept is None:
        return
    # Whoever stored the failure, or a stop, before the write above did not find it.
    session = await store.load(session_id)
    if (
        session is None
        or not fails_its_task(kept, session.status)
        or await task_failure_is_stored(store, session_id, task_id)
    ):
        await lifecycle.clear_completion_finalization(session_id=session_id, expected_marker=kept)


async def task_failure_is_stored(store: SessionStore, session_id: str, task_id: str) -> bool:
    """Whether the session's last turn has the event that ends ``task_id`` as failed.

    A cancellation that the task's worker had requested wins over the failure.
    """

    closed = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    ends = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=(EventType.TASK_FAILED, EventType.TASK_CANCELLED),
            after_sequence=closed[0].sequence if closed else None,
        )
    )
    return any(record.event.payload.get("task_id") == task_id for record in ends)


async def clear_ended_marker(lifecycle: EnvironmentLifecycle, session_id: str) -> None:
    """Clear a marker that was kept for the task whose failure is stored now.

    Everything the failure owes is stored, so an error here must not replace it.
    """

    try:
        marker = pending_completion_finalization_from_checkpoint(
            await lifecycle._session_store.load_checkpoint(session_id)
        )
        if marker is not None and COPY_BACK_ENDED_KEY in marker:
            await lifecycle.clear_completion_finalization(
                session_id=session_id, expected_marker=marker
            )
    except Exception as error:
        logger.warning(
            "Session %s: recovery has to clear the marker of its finished copy-back (%s).",
            session_id,
            type(error).__name__,
        )


async def start_cut_copy_back(lifecycle: EnvironmentLifecycle, session_id: str) -> None:
    """Start again the copy-back that a stop cut short.

    The stop is published and its worker is alive, so it goes on now, not at whatever this
    process does next with an environment. It was running before the stop and each stopped
    run has at most one, so it needs none of the slots that the sweep shares out, and waits
    for no other session's cleanup.
    """

    ends = lifecycle._retained_environment_ends
    while (
        (owner := lifecycle._active_environment_setups.get(session_id)) is not None
        and owner.stop_cut_copy_back
        and owner.cleanup_ready_for_retry
    ):
        running = owner.cleanup_settlement_task
        if running is not None and not running.done():
            # Its end wakes the caller, which asks again if the copy-back is still cut.
            return
        if (attempt := ends.open_attempt(session_id)) is None:
            lifecycle._start_retained_cleanup(session_id, owner)
            return
        await asyncio.wait([attempt])


def failed_finalization_retained_for_retry(owner: _ActiveEnvironmentSetup) -> bool:
    """Whether an earlier finalization's failure is durable and its owner will retry it."""

    error = owner.cleanup_error
    return (
        error is not None
        and binding_finalize_fatal_signal(error) is None
        and owner.cleanup_release_safe
        and owner.pending_finalize_failure_event is None
        and owner.cleanup_requires_finalize_retry
    )


def copied_back_by_a_retry(owner: _ActiveEnvironmentSetup) -> bool:
    """Whether a retry has finished the copy-back, and only its records or its marker are left.

    The failure that it repeated is then over, and a stop must not report it.
    """

    error = owner.cleanup_error
    return (
        error is not None
        and binding_finalize_fatal_signal(error) is None
        and not owner.cleanup_requires_finalize_retry
        and (
            owner.pending_completion_marker_clear is not None
            or owner.unrecorded_copy_back is not None
        )
    )


def cancelled_finalization_retained_for_retry(owner: _ActiveEnvironmentSetup) -> bool:
    """Return whether an earlier finalization's cancellation is now retry state.

    A cancelled binding finalization whose failure evidence is durable keeps
    its exact owner for a later bounded retry. Its cancellation belonged to the
    cancelled caller; replaying it into a later terminal publication (such as
    an interruption elected while completion copy-back waited) would strand
    that publication instead of letting the retained owner retry.
    """

    error = owner.cleanup_error
    return (
        error is not None
        and binding_finalize_explicit_cancellation(error) is not None
        and failed_finalization_retained_for_retry(owner)
    )


async def settle_swept_copy_back(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    registered_environment: RegisteredEnvironment,
) -> bool:
    """Whether a sweep already gave up the binding that a stop is about to finalize.

    A finalization that ended keeps its owner until it has succeeded, at once or in a
    retry, so without that owner nothing is left to copy. Only a marker may be left.
    """

    store = lifecycle._session_store
    latest = await latest_binding_event(
        store,
        session_id,
        registered_environment.spec.name,
        EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
        EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
    )
    if latest is None or latest.type is EventType.ENVIRONMENT_BINDING_STARTED:
        return False
    marker = await completed_turn_marker(store, session_id, registered_environment)
    if (
        marker is not None
        # A recovery still has to record files that were given up, and remove their sandbox.
        and DISCARD_KEY not in marker
        and await copy_back_is_done(store, session_id, marker)
    ):
        await lifecycle.clear_completion_finalization(session_id=session_id, expected_marker=marker)
    return True


def settled_stop_followed_closed_turn(checkpoint: Mapping[str, Any] | None) -> bool:
    """Whether the session's last run was stopped after its turn had already closed.

    That turn's environment may have been disposed of, as after a completed session.
    """

    settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    return (
        settled is not None
        and settled.outcome is InvocationTerminalOutcome.INTERRUPTED
        and settled.interaction_event_id is None
    )
