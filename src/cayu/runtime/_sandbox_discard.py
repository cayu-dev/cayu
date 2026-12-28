"""Go on without the files of a sandbox, because a person says so.

A session that owes a workspace copy-back can't go on until it is made. If the sandbox is
gone or can't be reached, it never will be. A person can then give the files up. That is
stored in the marker of the copy-back first, so a worker that comes back late writes
nothing. From then on the recovery that finishes that marker owns the rest, whoever asks for
it, and every other path leaves the sandbox to it:

1. the sandbox is removed, or its removal is tried;
2. the session lets go of the sandbox, and the marker says what became of it, in one write;
3. the history gets the event that says who gave the files up, why, and that answer;
4. the marker is cleared, and the turn ends.

A removal that can't be confirmed doesn't hold the session back: the answer names the
sandbox, and nothing else in the session knows it any more. The answer that the marker keeps
is the only source of the event, of every result and of the log.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from cayu._validation import copy_durable_record
from cayu.environments.factory import EnvironmentFactoryOperation, EnvironmentFactoryRequest
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.execution_profiles import ExecutionProfileIdentity, event_with_execution_profile_authority
from cayu.runtime._diagnostics import bound_diagnostic_text, exception_diagnostic
from cayu.runtime._environment_allocation import (
    ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
    _factory_reconnect_state_from_checkpoint,
)
from cayu.runtime._environment_allocation_records import load_allocation_event
from cayu.runtime._failure_ownership import recovering_now
from cayu.runtime._owed_copy_back import still_has_files_to_copy
from cayu.sessions._completion_finalization import (
    COPY_BACK_ENDED_KEY,
    DISCARD_KEY,
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    marker_bind_id,
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
)

if TYPE_CHECKING:
    from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
    from cayu.runtime._event_writer import RuntimeEventWriter
    from cayu.runtime._invocation_lifecycle import InvocationContext
    from cayu.runtime._session_recovery import SessionRecovery
    from cayu.sessions.records import CheckpointTransform
    from cayu.sessions.store import SessionStore

logger = logging.getLogger(__name__)

_DISCARDED = "SandboxDiscarded"


@dataclass
class SandboxDiscard:
    """One request, and what became of the sandbox once it was carried out."""

    session_id: str
    session_instance_id: str
    reason: str
    resolved_by: dict[str, Any] | None


_REQUESTED: ContextVar[SandboxDiscard | None] = ContextVar("cayu_sandbox_discard", default=None)
#: The session's instance and epoch that a person asked about.
_REQUESTED_RUN: ContextVar[tuple[str, str, int] | None] = ContextVar(
    "cayu_sandbox_discard_run", default=None
)


@contextmanager
def only_this_run(session: Session) -> Iterator[None]:
    """Let the recovery inside take over ``session`` as it was read, and no later run of it."""

    token = _REQUESTED_RUN.set((session.id, session.instance_id, session.run_epoch))
    try:
        yield
    finally:
        _REQUESTED_RUN.reset(token)


def require_requested_run(session: Session) -> None:
    """Checked in the write with which a recovery claims ``session``."""

    requested = _REQUESTED_RUN.get()
    if (
        requested is not None
        and requested[0] == session.id
        and requested != (session.id, session.instance_id, session.run_epoch)
    ):
        raise SessionStatusConflict(
            "The session went on in the meantime, so nothing was taken over or given up."
        )


@contextmanager
def discarding(discard: SandboxDiscard) -> Iterator[None]:
    """Let the recovery inside carry ``discard`` out. Any other session's ignores it."""

    token = _REQUESTED.set(discard)
    try:
        yield
    finally:
        _REQUESTED.reset(token)


def requested_discard(session: Session) -> SandboxDiscard | None:
    discard = _REQUESTED.get()
    if discard is None or (discard.session_id, discard.session_instance_id) != (
        session.id,
        session.instance_id,
    ):
        return None
    return discard


async def marker_given_up(
    lifecycle: EnvironmentLifecycle,
    session: Session,
    marker: dict[str, Any],
    discard: SandboxDiscard,
) -> dict[str, Any]:
    """``marker`` once its files are lost. It names the sandbox that is still to be removed."""

    known = lifecycle._allocation_coordinator.known_allocation(
        await lifecycle._session_store.load_checkpoint(session.id),
        environment_name=marker["environment_name"],
    )
    decision = {
        "reason": discard.reason,
        "resolved_by": discard.resolved_by,
        "allocation_id": None if known is None else known.intent.allocation_id,
    }
    return {**marker, COPY_BACK_ENDED_KEY: "lost", DISCARD_KEY: decision}


def discard_is_unfinished(checkpoint: dict[str, Any] | None) -> bool:
    """Whether a person's decision is stored and what follows from it isn't done yet."""

    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    return marker is not None and DISCARD_KEY in marker


def removes_allocation(
    lifecycle: EnvironmentLifecycle, checkpoint: dict[str, Any] | None, environment_name: str
) -> bool:
    """Whether a discard that is still to be finished owns the removal of this allocation.

    Its removal goes on when the provider can't be reached, which a retry of the removal
    alone would wait for. Without such a marker, or if it names another allocation, the
    removal stays with whoever else finishes it.
    """

    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    decision = None if marker is None else marker.get(DISCARD_KEY)
    if marker is None or decision is None or marker["environment_name"] != environment_name:
        return False
    known = lifecycle._allocation_coordinator.known_allocation(
        checkpoint, environment_name=environment_name
    )
    return known is not None and known.intent.allocation_id == decision["allocation_id"]


async def require_something_to_discard(store: SessionStore, session: Session) -> str:
    """Which copy-back can be given up. Refuses a request that would change nothing."""

    checkpoint = await store.load_checkpoint(session.id)
    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    if marker is not None and (still_has_files_to_copy(marker) or DISCARD_KEY in marker):
        return marker_bind_id(marker)
    if marker is not None:
        raise SessionStatusConflict(
            "The session's files are settled, and only the cleanup of its last turn is left; "
            "recover it (recover_incomplete_session)."
        )
    raise SessionStatusConflict(
        "The session owes no workspace copy-back; there is nothing to discard."
    )


async def settled_by_recovery(
    recovery: SessionRecovery, session: Session
) -> IncompleteSessionRecoveryResult | None:
    """Copy the files back after all, or finish an earlier discard. ``None`` if neither."""

    if session.status is SessionStatus.RUNNING:
        # A recovery that is asked for takes a session over from its worker at once.
        raise SessionStatusConflict(
            "The session still runs. Wait until it ends, or don't ask to recover it first if "
            "its worker is lost."
        )
    try:
        # A person says that its worker is lost, also one that is still copying back.
        with only_this_run(session), recovering_now(session.id, None):
            result = await recovery.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session.id)
            )
    except Exception as error:
        logger.warning(
            "Session %s: its files could not be copied back (%s).",
            session.id,
            type(error).__name__,
        )
        return None
    if {
        IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
        IncompleteSessionRecoveryAction.DISCARDED_SANDBOX,
    }.intersection(result.actions):
        return result
    return None


async def record_discard(
    writer: RuntimeEventWriter,
    session: Session,
    marker: dict[str, Any],
    *,
    outcome: str,
    execution_profile: ExecutionProfileIdentity,
) -> Event:
    """Store once who gave the files of ``marker`` up and why, and what became of the sandbox."""

    decision = marker[DISCARD_KEY]
    identity = f"cayu:sandbox-discard\0{session.instance_id}\0{marker_bind_id(marker)}"
    event = event_with_runtime_payload_authority(
        event_with_execution_profile_authority(
            event_with_runtime_generated_id(
                Event(
                    id=str(uuid5(NAMESPACE_URL, identity)),
                    type=EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
                    session_id=session.id,
                    agent_name=session.agent_name,
                    environment_name=marker["environment_name"],
                    payload={
                        "binding_generation_id": marker["binding_generation_id"],
                        "outcome": outcome,
                        "error_type": _DISCARDED,
                        "error": (
                            "The sandbox was discarded by request. Files in it that weren't "
                            f"copied back are lost. {decision['sandbox']}"
                        ),
                        "reason": decision["reason"],
                        "resolved_by": decision["resolved_by"],
                    },
                )
            ),
            execution_profile,
        ),
        "binding_generation_id",
    )
    # Some recoveries report to nobody, so whoever finishes a discard also logs the answer.
    logger.warning("Session %s: %s", session.id, event.payload["error"])
    if await writer.is_persisted(event):
        return event
    persisted = await writer.persist(event)
    await writer.fan_out_persisted([persisted])
    return persisted


async def remove_sandbox(
    lifecycle: EnvironmentLifecycle,
    session: Session,
    invocation_context: InvocationContext,
    marker: dict[str, Any],
) -> dict[str, Any]:
    """Remove the sandbox of files that were given up. The marker then says what became of it.

    Whatever the provider answers, the session then has no sandbox any more, so its next
    turn gets a new one. That and the answer are stored together: from then on only the
    marker, and the event made from it, know a sandbox that may still be running.
    """

    if "sandbox" in marker[DISCARD_KEY]:
        return marker
    from cayu.runtime._environment_lifecycle import _command_binding_key

    environment = invocation_context.registered_environment
    assert environment is not None
    name, factory = environment.spec.name, environment.factory
    store, coordinator = lifecycle._session_store, lifecycle._allocation_coordinator
    checkpoint = await store.load_checkpoint(session.id)
    reconnect, owner = _factory_reconnect_state_from_checkpoint(checkpoint, environment_name=name)
    known = coordinator.known_allocation(checkpoint, environment_name=name)
    answered: dict[str, Any] = {}

    def settle(answer: str, let_go: Callable[[dict[str, Any]], None] | None) -> CheckpointTransform:
        answered.update({**marker, DISCARD_KEY: {**marker[DISCARD_KEY], "sandbox": answer}})

        def transform(current: Session, stored: dict[str, Any] | None) -> dict[str, Any]:
            if (current.instance_id, current.run_epoch) != (
                session.instance_id,
                session.run_epoch,
            ) or pending_completion_finalization_from_checkpoint(stored) != marker:
                raise SessionStatusConflict("The session changed while its sandbox was discarded.")
            copied = copy_durable_record(stored, "checkpoint")
            if let_go is not None:
                let_go(copied)
            copied[PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY] = answered
            return copied

        return transform

    if factory is None or (known is None and not reconnect):
        answer = f"Cayu has no sandbox of environment {name!r} on record that it could remove."
        await store.transform_checkpoint(session.id, settle(answer, None))
        return answered
    if (known is not None and known.intent.session_id != session.id) or (
        reconnect and owner != session.id
    ):
        answer = f"The sandbox of environment {name!r} belongs to another session and stays."
        await store.transform_checkpoint(session.id, settle(answer, None))
        return answered

    metadata = reconnect or (known.reconnect_metadata if known is not None else None) or {}
    request = EnvironmentFactoryRequest(
        session_id=session.id,
        agent_name=invocation_context.registered_agent.spec.name,
        environment_name=name,
        operation=EnvironmentFactoryOperation.RECONNECT,
        reconnect_metadata=metadata,
    )

    async def is_gone() -> bool:
        try:
            return bool(metadata) and await factory.is_allocation_disposed(request) is True
        except Exception:
            return False  # Not reachable is not gone.

    label = f"environment {name!r}, factory {type(factory).__name__}"
    if known is not None:
        # One that starts with its first use has a reserved name, and no id on record.
        resource = None
        for phase, key in (("acknowledged", "resource_id"), ("prepared", "resource_name")):
            named = await load_allocation_event(store, known.intent, phase)
            resource = resource or (None if named is None else named.payload.get(key))
        label = (
            f"{resource or 'allocation ' + known.intent.allocation_id} "
            f"(environment {name!r}, provider {known.intent.scope.provider})"
        )
    saved = await store.load_session_operation(session.id, _command_binding_key(name))
    allocation = None if saved is None else saved.get("allocation")

    def let_go(copied: dict[str, Any]) -> None:
        _drop_allocation(copied, session, name, metadata, allocation)

    receipt = coordinator.receipt_from_checkpoint(checkpoint, environment_name=name)
    if (known is None or receipt is not None) and await is_gone():
        await coordinator.retire_disposed(
            session_id=session.id,
            environment_name=name,
            transform=settle(f"Its sandbox {label} was already gone.", let_go),
            proof="attested",
        )
    else:
        try:
            if known is None:
                raise RuntimeError("Its environment factory records no allocation to remove.")
            await lifecycle.reap_pending_allocation(
                session=session,
                registered_agent=invocation_context.registered_agent,
                registered_environment=environment,
                execution_profile=invocation_context.profile,
                invocation_context=invocation_context,
                published=True,
            )
            answer = f"Its sandbox {label} was removed."
        except Exception as error:
            if await is_gone():
                answer = f"Its sandbox {label} is gone."
            else:
                diagnostic = exception_diagnostic(error, redactor=lifecycle._secret_redactor)
                answer = bound_diagnostic_text(
                    f"Its sandbox {label} may still be running, because its removal could not "
                    "be confirmed. Cayu won't try again: check it with its provider. "
                    f"{diagnostic.error_type}: {diagnostic.message}"
                )
        await store.transform_checkpoint(session.id, settle(answer, let_go))
    lifecycle._retire_preserved_factory_runners(session.id, session.instance_id, name, metadata)
    return answered


def _drop_allocation(
    copied: dict[str, Any],
    session: Session,
    name: str,
    metadata: dict[str, Any],
    allocation: str | None,
) -> None:
    from cayu.runtime._environment_lifecycle import (
        _ALLOCATION_GENERATIONS_KEY,
        _PENDING_ALLOCATION_DISPOSAL_KEY,
        _RETIRED_ALLOCATION_DISPOSAL_KEY,
    )

    for key in (
        _PENDING_ALLOCATION_DISPOSAL_KEY,
        ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
        ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
        ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY,
        ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
        ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
        ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
    ):
        values = copied.get(key, {})
        values.pop(name, None)
        if not values:
            copied.pop(key, None)
    # The next sandbox is another one, so its binds are told apart from this one's.
    copied.setdefault(_ALLOCATION_GENERATIONS_KEY, {})[name] = {
        "session_instance_id": session.instance_id,
        "reconnect_metadata": metadata,
        "successor_generation": uuid4().hex,
    }
    if allocation is not None:
        # The binding that an eager Docker sandbox saved is over too. Without this, closing
        # the session would look for the sandbox again to finish that binding.
        copied.setdefault(_RETIRED_ALLOCATION_DISPOSAL_KEY, {})[name] = {
            "reconnect_metadata": metadata,
            "state": {DISCARD_KEY: True},
            "allocation_fingerprint": allocation,
        }


def with_answer(result: IncompleteSessionRecoveryResult) -> IncompleteSessionRecoveryResult:
    """``result`` saying what the event of a discard says, whoever's recovery finished it."""

    for event in result.events:
        if (
            event.payload.get("error_type") == _DISCARDED
            and event.payload["error"] not in result.message
        ):
            return result.model_copy(
                update={"message": f"{event.payload['error']} {result.message}"}
            )
    return result


def with_way_on(result: IncompleteSessionRecoveryResult) -> IncompleteSessionRecoveryResult:
    """``result`` with what a person can do, if somebody else held the session."""

    if {
        IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
        IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
    }.intersection(result.actions):
        way_on = (
            "Wait until it ends, or ask again once its worker is gone."
            if result.status is SessionStatus.RUNNING
            else "If they can't, `cayu session discard-sandbox SESSION_ID --recover-first --reason "
            '"..."` takes the session over, tries once more to copy them back, and gives them '
            "up if that fails (in Python, recover_first=True)."
        )
        return result.model_copy(
            update={
                "message": (
                    f"{result.message} Nothing was given up: whoever holds the session may "
                    f"still copy its files back. {way_on}"
                )
            }
        )
    return result
