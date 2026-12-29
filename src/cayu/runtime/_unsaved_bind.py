"""The files of a run whose worker is lost before its end.

A worker that ends its run stores a marker of the copy-back it owes, and whoever comes next
saves the files first. A worker that is killed stores nothing. So a bind whose files are
copied back leaves a record from the start: a session operation has what another process
needs to reattach, and one checkpoint key names it. Both are written together, before the
first tool can change a file.

====================================  ====================================================
What happens to the run               What becomes of the key
====================================  ====================================================
It ends, or is stopped                Its marker takes the key's place, in the same write.
It ends and owes nothing              The key is removed.
It is lost, and recovery ends it      The session owes its files. Recovery puts the marker in
                                      the key's place and copies them back.
It is lost, and failed, and only its  Nobody can save its files. The key stays and owes
process could reach the files         nothing, and the history says that they may be lost.
It is lost, and recovery goes on      Recovery takes the workspace over as the lost worker
with it                               left it, and the run ends as any other.
====================================  ====================================================
"""

from __future__ import annotations

import logging
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import copy_durable_record
from cayu.environments.bindings import SyncBinding, WorkspaceBinding, _should_sync_back
from cayu.environments.deferred import DeferredWorkspaceBinding
from cayu.environments.docker_coding import DockerCodingWorkspaceBinding
from cayu.runtime._copy_back_claim import had_marker
from cayu.runtime._environment_allocation import _factory_reconnect_state_from_checkpoint
from cayu.sessions._completion_finalization import (
    UNSAVED_BIND_CHECKPOINT_KEY,
    lost_run_owes_files,
    unsaved_bind_from_checkpoint,
)
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import SessionStatus

if TYPE_CHECKING:
    from cayu.execution_profiles import ExecutionProfileIdentity
    from cayu.runtime._environment_lifecycle import EnvironmentLifecycle, _ActiveEnvironmentSetup
    from cayu.runtime._invocation_lifecycle import InvocationContext
    from cayu.runtime._runtime_records import RegisteredEnvironment
    from cayu.sessions.records import Session
    from cayu.sessions.store import SessionStore

logger = logging.getLogger(__name__)


def _unsaved_bind_key(environment_name: str) -> str:
    return "unsaved-bind:v1:" + sha256(environment_name.encode()).hexdigest()


def _publisher(binding: WorkspaceBinding) -> SyncBinding | None:
    """The binding that copies the files back, if Cayu knows how it does."""

    publisher = binding._source_publisher()
    if isinstance(publisher, DeferredWorkspaceBinding):
        state = publisher._materialized()
        if state is None or state.binding is None:
            return None
        publisher = state.binding._source_publisher()
    return publisher if isinstance(publisher, SyncBinding) else None


async def record_bind(
    lifecycle: EnvironmentLifecycle,
    session: Session,
    environment: RegisteredEnvironment,
    execution_profile: ExecutionProfileIdentity | None,
) -> None:
    """Store how another process finds the files of this bind, until they are saved.

    The baseline is captured before tools can change the sandbox. This is private recovery
    state, not a completion or publication receipt.
    """

    from cayu.runtime._environment_lifecycle import _command_binding_key

    binding, bound = environment.environment.binding, environment.bound_workspace
    if binding is None or bound is None or execution_profile is None:
        return
    name, bind_id = environment.spec.name, environment.bind_id
    publisher = _publisher(binding)
    unsaved = publisher is not None and _should_sync_back(publisher.sync_back, "completed")
    commands = type(binding) is DockerCodingWorkspaceBinding and environment.factory_backed
    if not (unsaved or commands):
        return
    # A command's result is recovered from the same record.
    key = _command_binding_key(name) if commands else _unsaved_bind_key(name)
    recovers = binding._recovers_completion_finalization(bound)
    record = {
        "record_type": "cayu.command_binding.v1",
        "session_instance_id": session.instance_id,
        "source_run_epoch": session.run_epoch,
        "binding_generation_id": environment.binding_generation_id,
        "bind_id": bind_id,
        "execution_profile": execution_profile.fingerprint,
        "environment": name,
        "allocation": environment.live_allocation_fingerprint,
        # Without it nobody can reattach. The files are then a person's to give up.
        "binding_state": (
            (binding._completion_finalization_recovery_state(bound) or {}) if recovers else {}
        ),
    }

    def publish(
        current: Session, checkpoint: dict[str, Any] | None, previous: dict[str, Any] | None
    ) -> SessionOperationPublication:
        if (current.instance_id, current.run_epoch) != (session.instance_id, session.run_epoch):
            raise SessionRunFenced("The bind of a workspace lost its invocation.")
        if (
            commands
            and previous is not None
            and previous != record
            and (
                type(previous.get("source_run_epoch")) is not int
                or previous["source_run_epoch"] >= session.run_epoch
            )
        ):
            raise RuntimeError("Command binding source generation conflicts.")
        reattaches = recovers
        if not commands and environment.factory_backed:
            reconnect, owner = _factory_reconnect_state_from_checkpoint(
                checkpoint, environment_name=name
            )
            if owner != session.id or not reconnect:
                # Its factory would make another sandbox, and an empty one looks like files
                # that were deleted.
                record["binding_state"], reattaches = {}, False
        copied = {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
        if unsaved:
            assert publisher is not None
            copied[UNSAVED_BIND_CHECKPOINT_KEY] = {
                "version": 1,
                "environment_name": name,
                "binding_generation_id": environment.binding_generation_id,
                "bind_id": bind_id,
                "operation_key": key,
                "owed_after_stop": _should_sync_back(publisher.sync_back, "interrupted"),
                "reattaches": reattaches,
            }
        return SessionOperationPublication(checkpoint=copied, operation_records={key: record})

    setup = lifecycle._active_environment_setups.get(session.id)
    if unsaved and setup is not None:
        # First, so that a write cut off after its commit is still settled at the end.
        setup.copy_back_claim.unsaved_bind = bind_id
    await lifecycle._session_store.publish_session_operation(
        session.id,
        idempotency_key=key,
        operation_transform=publish,
        events=[],
        expected_statuses={session.status},
        expected_run_epoch=session.run_epoch,
    )


def still_to_be_tried(owner: _ActiveEnvironmentSetup | None) -> bool:
    """Whether the copy-back failed and this process tries it again.

    The key stays until then, since the process may be lost first.
    """

    return owner is not None and (
        owner.cleanup_requires_finalize_retry or owner.pending_finalize_failure_event is not None
    )


async def settle_unsaved_bind(
    lifecycle: EnvironmentLifecycle, session_id: str, owner: _ActiveEnvironmentSetup | None
) -> None:
    """Remove the key of a bind that ended without a marker, so that nothing is owed."""

    claim = None if owner is None else owner.copy_back_claim
    if claim is None or claim.unsaved_bind is None:
        return
    bind_id = claim.unsaved_bind
    if had_marker(owner):
        # It took the key's place.
        claim.unsaved_bind = None
        return

    def settle(_: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
        unsaved = unsaved_bind_from_checkpoint(checkpoint)
        if checkpoint is None or unsaved is None or unsaved["bind_id"] != bind_id:
            return checkpoint
        copied = copy_durable_record(checkpoint, "checkpoint")
        del copied[UNSAVED_BIND_CHECKPOINT_KEY]
        return copied

    try:
        await lifecycle._session_store.transform_checkpoint(session_id, settle)
    except Exception:
        # The cleanup goes on. Recovery sees what became of the files.
        logger.warning("Session %s still names a bind that has ended.", session_id, exc_info=True)
        return
    claim.unsaved_bind = None


async def lost_run_marker(
    store: SessionStore, session: Session, checkpoint: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The marker that the lost worker of an ended run would have stored, if it owes files."""

    unsaved = unsaved_bind_from_checkpoint(checkpoint)
    if (
        unsaved is None
        or not lost_run_owes_files(session.status, checkpoint)
        or session.status not in (SessionStatus.INTERRUPTED, SessionStatus.FAILED)
    ):
        return None
    record = await store.load_session_operation(session.id, unsaved["operation_key"])
    if (
        record is None
        or record.get("bind_id") != unsaved["bind_id"]
        or record.get("session_instance_id") != session.instance_id
    ):
        raise RuntimeError("The files of a lost run have no record of their bind any more.")
    return {
        "version": 1,
        "outcome": "failed" if session.status is SessionStatus.FAILED else "interrupted",
        "task_id": None,
        "environment_name": unsaved["environment_name"],
        "binding_generation_id": unsaved["binding_generation_id"],
        "bind_id": unsaved["bind_id"],
        "execution_profile_fingerprint": record["execution_profile"],
        "binding_state": record["binding_state"],
    }


async def lost_bind_operation(
    store: SessionStore,
    session: Session,
    invocation_context: InvocationContext | None,
    environment: RegisteredEnvironment | None,
) -> dict[str, Any] | None:
    """The record of the bind that a recovery takes over when it goes on with a lost run.

    Binding afresh would delete the files of a turn that then completes. Only a recovery has
    a claim, so any other bind reads nothing here.
    """

    if (
        invocation_context is None
        or invocation_context.recovery_claim_id is None
        or environment is None
        or environment.bound_workspace is not None
    ):
        return None
    fields = await store.load_checkpoint_fields([session.id], [UNSAVED_BIND_CHECKPOINT_KEY])
    unsaved = unsaved_bind_from_checkpoint(fields.get(session.id))
    if unsaved is None or unsaved["environment_name"] != environment.spec.name:
        return None
    record = await store.load_session_operation(session.id, unsaved["operation_key"])
    if record is None or record.get("bind_id") != unsaved["bind_id"]:
        raise RuntimeError("The files of a lost run have no record of their bind any more.")
    if record.get("source_run_epoch") == session.run_epoch:
        return None
    return {"operation_key": unsaved["operation_key"], **record}
