"""Private opt-in first-message root creation delivery and no-write admission probe.

A trusted application owner owns durable store/access/event-scoped election,
pin retention, and pre-submission expectation acknowledgement. Only the single
positively acknowledged fresh winner enters root CREATE; duplicate, restarted,
or uncertain callers probe read-only and never execute again or fall back to
resume.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Protocol

from cayu._resource_access_binding import ResourceExecutionBinding
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import canonical_durable_json_bytes, require_durable_clean_nonblank
from cayu.deadlines import admit_handler_run, current_execution_deadline, new_run_execution_deadline
from cayu.messages import Message
from cayu.resource_access import (
    ResourceAccessPolicy,
    _current_execution_policy,
    _runtime_owned_store_access,
    current_binding,
    current_data_bounds,
    current_execution_labels,
    effective_bounds,
)
from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
from cayu.runtime._delivery_outcome import (
    _CompletedDeliveryProof,
    _FailedDeliveryProof,
    _probe_original_interaction_outcome,
)
from cayu.runtime._delivery_support import (
    _DeliveryInstanceMismatch,
    _drain_delivery,
    _matches_delivery_source,
    _require_sha256,
)
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.runtime._run_settlement import current_cancellation_requests
from cayu.runtime.application_lifecycle import _admitted_entrance, _tracked_entrance
from cayu.runtime.public_authority import public_authority_alias_is_reserved
from cayu.sessions._invocation_lifecycle import (
    CreateInvocationCommand,
    InvocationCreationExpectation,
    InvocationCreationProof,
    _reconcile_invocation_creation_profile_from_state,
    invocation_creation_expectation,
)
from cayu.sessions._invocation_scope import _current_session_run_epoch
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session
from cayu.sessions.requests import (
    RunRequest,
    run_request_authority_is_runtime_generated,
    runtime_prepared_session_authority,
)
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.standing_deployment import _StandingApproval


class _FirstDeliveryConflict(ValueError):
    """Target, intent, alias, or session state conflicts with the first-delivery pin."""


class _FirstDeliveryUncertain(RuntimeError):
    """Reservation or preparation acknowledgement was missing, ambiguous, or refused."""


class _FirstDeliveryProbeStatus(StrEnum):
    ADMITTED = "admitted"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class _FirstDeliveryPin:
    session_id: str
    agent_name: str
    text: str = field(repr=False)
    intent_sha256: str = ""

    def __post_init__(self) -> None:
        require_durable_clean_nonblank(self.session_id, "session_id")
        if public_authority_alias_is_reserved(self.session_id):
            raise _FirstDeliveryConflict("First-message delivery rejects reserved session IDs.")
        require_durable_clean_nonblank(self.agent_name, "agent_name")
        if type(self.text) is not str:
            raise TypeError("text must be a string.")
        body = {
            "schema": "cayu.first-text-delivery-intent.v1",
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "message": Message.text("user", self.text).model_dump(mode="json"),
        }
        expected = sha256(canonical_durable_json_bytes(body, "first delivery intent")).hexdigest()
        if not self.intent_sha256:
            object.__setattr__(self, "intent_sha256", expected)
        elif _require_sha256(self.intent_sha256, "intent_sha256") != expected:
            raise _FirstDeliveryConflict("First delivery intent digest does not match pin.")


@dataclass(frozen=True, slots=True)
class _FirstDeliveryPreparation:
    """Durable pre-submission evidence bound to pin intent and owner reservation (no plaintext)."""

    session_id: str
    intent_sha256: str
    reservation_id: str
    attempt_nonce: str
    expectation: InvocationCreationExpectation

    def __post_init__(self) -> None:
        require_durable_clean_nonblank(self.session_id, "session_id")
        _require_sha256(self.intent_sha256, "intent_sha256")
        require_durable_clean_nonblank(self.reservation_id, "reservation_id")
        require_durable_clean_nonblank(self.attempt_nonce, "attempt_nonce")
        if type(self.expectation) is not InvocationCreationExpectation:
            raise TypeError("expectation must be an InvocationCreationExpectation.")
        validated = InvocationCreationExpectation.model_validate(
            self.expectation.model_dump(mode="python")
        )
        if validated.session_id != self.session_id:
            raise _FirstDeliveryConflict("Preparation expectation belongs to another session.")
        object.__setattr__(self, "expectation", validated)


@dataclass(frozen=True, slots=True)
class _FirstDeliveryElection:
    elected: bool
    reservation_id: str
    attempt_nonce: str | None = None
    preparation: _FirstDeliveryPreparation | None = None

    def __post_init__(self) -> None:
        if type(self.elected) is not bool:
            raise _FirstDeliveryUncertain("Delivery election flag must be a strict boolean.")
        try:
            require_durable_clean_nonblank(self.reservation_id, "reservation_id")
        except (TypeError, ValueError) as exc:
            raise _FirstDeliveryUncertain(
                "Delivery election requires a valid reservation_id."
            ) from exc
        if self.elected:
            if self.preparation is not None:
                raise _FirstDeliveryUncertain(
                    "Fresh delivery election cannot carry a prior preparation."
                )
            if type(self.attempt_nonce) is not str:
                raise _FirstDeliveryUncertain(
                    "Fresh delivery election requires a nonblank attempt_nonce."
                )
            try:
                require_durable_clean_nonblank(self.attempt_nonce, "attempt_nonce")
            except (TypeError, ValueError) as exc:
                raise _FirstDeliveryUncertain(
                    "Fresh delivery election requires a nonblank attempt_nonce."
                ) from exc
        else:
            if self.attempt_nonce is not None:
                raise _FirstDeliveryUncertain(
                    "Non-elected delivery record cannot carry a fresh attempt_nonce."
                )
            if self.preparation is not None and (
                type(self.preparation) is not _FirstDeliveryPreparation
                or self.preparation.reservation_id != self.reservation_id
            ):
                raise _FirstDeliveryUncertain(
                    "Non-elected preparation must match its reservation_id."
                )


@dataclass(frozen=True, slots=True)
class _FirstDeliveryProbeResult:
    """Read-only historical CREATE admission classification and optional terminal proof."""

    status: _FirstDeliveryProbeStatus
    proof: InvocationCreationProof | None = None
    terminal: _CompletedDeliveryProof | _FailedDeliveryProof | None = None

    @property
    def completion(self) -> _CompletedDeliveryProof | None:
        return self.terminal if isinstance(self.terminal, _CompletedDeliveryProof) else None


class _FirstDeliveryOwner(Protocol):
    async def elect_delivery(self, pin: _FirstDeliveryPin) -> _FirstDeliveryElection: ...

    async def acknowledge_preparation(
        self, election: _FirstDeliveryElection, preparation: _FirstDeliveryPreparation
    ) -> _FirstDeliveryPreparation: ...


@dataclass(slots=True)
class _FirstDeliveryHandoff:
    """One-shot per-call handoff acknowledging CREATE expectation before native apply."""

    app: CayuApp
    owner: _FirstDeliveryOwner
    pin: _FirstDeliveryPin
    election: _FirstDeliveryElection
    message: Message
    caller_binding: ResourceExecutionBinding | None = None
    caller_policy: ResourceAccessPolicy | None = None
    caller_labels: dict[str, str] = field(default_factory=dict)
    approval: _StandingApproval | None = None
    _prepared: bool = False

    def validate_request(self, request: RunRequest) -> None:
        if current_binding() != self.caller_binding:
            raise ResourceAccessDenied()
        if (
            self.caller_binding is not None
            and not request.labels
            and current_execution_labels() != self.caller_labels
        ):
            raise ResourceAccessDenied()
        if (
            request.session_id != self.pin.session_id
            or request.agent_name != self.pin.agent_name
            or request.parent_session_id is not None
            or request.task_id is not None
            or runtime_prepared_session_authority(request) is not None
            or run_request_authority_is_runtime_generated(
                request, field_name="session_id", value=self.pin.session_id
            )
        ):
            raise _FirstDeliveryConflict("First-message delivery requires an explicit root run.")

    def validate_run(
        self,
        request: RunRequest,
        participant_execution_key: str | None,
        execution_to_wait: object | None,
    ) -> None:
        if participant_execution_key is not None or execution_to_wait is not None:
            raise PermissionError("First-message delivery requires ordinary root creation.")
        self.validate_request(request)
        if request.messages != [Message.text("user", self.pin.text)]:
            raise _FirstDeliveryConflict("Root input differs from the delivery pin.")

    async def _require_live_creation_access(self, request: RunRequest) -> None:
        if current_binding() != self.caller_binding:
            raise ResourceAccessDenied()
        if self.caller_binding is not None:
            policies: list[ResourceAccessPolicy | None] = [self.app.resource_access_policy]
            if self.caller_policy is not self.app.resource_access_policy:
                policies.append(self.caller_policy)
            for policy in policies:
                bounds = await effective_bounds(self.caller_binding, policy)
                bounds.require_creation(request, None)
                if not bounds.matches(request.labels, "execute"):
                    raise ResourceAccessDenied()

    async def prepare_creation(
        self, command: CreateInvocationCommand, invocation: InvocationContext
    ) -> None:
        invocation.require_runtime_authority()
        if self._prepared:
            raise _FirstDeliveryConflict("First-message creation handoff cannot be prepared twice.")
        self._prepared = True
        nonce = self.election.attempt_nonce
        if nonce is None:
            raise _FirstDeliveryUncertain("Elected delivery lacks an attempt nonce.")
        self.validate_request(command.request)
        if (
            command.session_id != self.pin.session_id
            or tuple(command.request.messages) != command.interaction_source_messages
            or not _matches_delivery_source(
                self.app, self.pin.text, self.message, command.interaction_source_messages
            )
        ):
            raise _FirstDeliveryConflict("Prepared creation drifted from pinned target/intent.")
        policy_before_ack = _current_execution_policy()
        labels_before_ack = current_execution_labels()
        cancel_before_ack = current_cancellation_requests()
        await self._require_live_creation_access(command.request)
        if self.approval is not None:
            self.approval.require_submission(command.active_profile.profile)
        expectation = invocation_creation_expectation(command)
        prep = _FirstDeliveryPreparation(
            session_id=command.session_id,
            intent_sha256=self.pin.intent_sha256,
            reservation_id=self.election.reservation_id,
            attempt_nonce=nonce,
            expectation=expectation,
        )
        try:
            ack = await self.owner.acknowledge_preparation(self.election, prep)
        except Exception as exc:
            raise _FirstDeliveryUncertain("Preparation acknowledgement failed.") from exc
        if type(ack) is not _FirstDeliveryPreparation or ack != prep:
            raise _FirstDeliveryUncertain("Preparation acknowledgement did not match evidence.")

        def recheck_sync() -> None:
            task = asyncio.current_task()
            if (task is not None and task.cancelling() > 0) or (
                current_cancellation_requests() != cancel_before_ack
            ):
                raise asyncio.CancelledError()
            refuse_run_after_task_cancellation()
            if self.approval is not None:
                self.approval.require_submission(command.active_profile.profile)
            command.request.execution_deadline.require_admission("run")
            current_execution_deadline().require_admission("run")
            if (
                current_binding() != self.caller_binding
                or _current_execution_policy() is not policy_before_ack
            ):
                raise ResourceAccessDenied()
            if self.caller_binding is not None and current_execution_labels() != labels_before_ack:
                raise ResourceAccessDenied()
            if invocation_creation_expectation(command) != expectation:
                raise _FirstDeliveryConflict(
                    "Prepared creation command changed after acknowledgement."
                )

        recheck_sync()
        async with _runtime_owned_store_access():
            existing = await self.app.session_store.load(self.pin.session_id)
        await self._require_live_creation_access(command.request)
        recheck_sync()
        if existing is not None:
            if (
                self.caller_binding is not None
                and existing.invocation.resource_access != self.caller_binding
            ):
                raise ResourceAccessDenied()
            raise _FirstDeliveryConflict(
                "Pinned root session appeared during preparation acknowledgement."
            )


@_tracked_entrance
async def _probe_first_text_delivery_tracked(
    app: CayuApp,
    *,
    pin: _FirstDeliveryPin,
    preparation: _FirstDeliveryPreparation | None,
) -> _FirstDeliveryProbeResult:
    if type(pin) is not _FirstDeliveryPin:
        raise TypeError("pin must be a _FirstDeliveryPin.")
    if _current_session_run_epoch(pin.session_id) is not None:
        raise _FirstDeliveryConflict("Re-entrant first delivery on a running session is denied.")
    if preparation is not None and (
        type(preparation) is not _FirstDeliveryPreparation
        or (preparation.session_id, preparation.intent_sha256)
        != (pin.session_id, pin.intent_sha256)
    ):
        raise _FirstDeliveryConflict("Preparation evidence conflicts with delivery pin.")

    caller_binding = current_binding()
    caller_policy = _current_execution_policy()

    async def load_authorized_snapshot(prior_session: Session | None = None):
        if current_binding() != caller_binding or _current_execution_policy() is not caller_policy:
            raise ResourceAccessDenied()
        resolved_id, _ = await app._resolve_public_session_authority(pin.session_id)
        if resolved_id != pin.session_id:
            raise _FirstDeliveryConflict("Session target resolved to another canonical session.")
        active_bounds = await current_data_bounds()
        inspections = [] if active_bounds is None else [active_bounds]
        if caller_binding is not None:
            if active_bounds is None or caller_policy is not app.resource_access_policy:
                inspections.append(
                    await effective_bounds(caller_binding, app.resource_access_policy)
                )
            if active_bounds is None and caller_policy is not app.resource_access_policy:
                inspections.append(await effective_bounds(caller_binding, caller_policy))
        expected_instance = (
            None if preparation is None else preparation.expectation.session_instance_id
        )

        def validate_locked(locked: Session) -> None:
            for bounds in inspections:
                bounds.require_action(locked, "inspect_state")
            if caller_binding is not None and caller_binding != locked.invocation.resource_access:
                raise ResourceAccessDenied()
            if expected_instance is not None and locked.instance_id != expected_instance:
                raise _DeliveryInstanceMismatch

        try:
            loaded_session, loaded_cp = await load_runtime_session_checkpoint_snapshot(
                app._runtime_session_store,
                resolved_id,
                persist_migration=False,
                validate_locked_session=validate_locked,
            )
        except _DeliveryInstanceMismatch:
            return None
        except KeyError:
            if prior_session is not None:
                for bounds in inspections:
                    bounds.require_action(prior_session, "inspect_state")
            return None
        if preparation is None:
            return None
        if loaded_session.agent_name != pin.agent_name:
            raise _FirstDeliveryConflict("Session agent does not match pinned delivery target.")
        try:
            matched = _reconcile_invocation_creation_profile_from_state(
                loaded_session, loaded_cp, preparation.expectation
            )
        except SessionRunFenced:
            return None
        if matched is None:
            return None
        return loaded_session, loaded_cp, matched[0], matched[1]

    initial = await load_authorized_snapshot()
    if initial is None:
        return _FirstDeliveryProbeResult(_FirstDeliveryProbeStatus.UNKNOWN)
    session, checkpoint, proof, active_profile = initial

    async def recheck():
        refreshed = await load_authorized_snapshot(session)
        if refreshed is None or refreshed[2] != proof or refreshed[3] != active_profile:
            return None
        return refreshed[0], refreshed[1]

    terminal = await _probe_original_interaction_outcome(
        app,
        session=session,
        checkpoint=checkpoint,
        active_profile=active_profile,
        recheck_snapshot=recheck,
    )
    return _FirstDeliveryProbeResult(_FirstDeliveryProbeStatus.ADMITTED, proof, terminal)


async def _probe_first_text_delivery(
    app: CayuApp,
    *,
    pin: _FirstDeliveryPin,
    preparation: _FirstDeliveryPreparation | None,
) -> _FirstDeliveryProbeResult:
    """Coherent no-write probe classifying historical CREATE admission or unknown.

    Intended for top-level managed workers; nested calls inheriting an active
    run fence for the same ``session_id`` are conservatively refused even across
    stores.
    """
    return await _probe_first_text_delivery_tracked(app, pin=pin, preparation=preparation)


def _first_delivery_request(
    pin: _FirstDeliveryPin, *, labels: dict[str, str] | None = None
) -> RunRequest:
    return RunRequest(
        agent_name=pin.agent_name,
        session_id=pin.session_id,
        messages=[Message.text("user", pin.text)],
        labels=dict(labels or {}),
    )


@_admitted_entrance
async def _deliver_first_text_run_admitted(
    app: CayuApp,
    owner: _FirstDeliveryOwner,
    *,
    pin: _FirstDeliveryPin,
    approval: _StandingApproval | None = None,
    task_labels: dict[str, str] | None = None,
    replay_only: bool = False,
) -> _FirstDeliveryProbeResult | None:
    if type(pin) is not _FirstDeliveryPin:
        raise TypeError("pin must be a _FirstDeliveryPin.")
    if _current_session_run_epoch(pin.session_id) is not None:
        raise _FirstDeliveryConflict("Re-entrant first delivery on a running session is denied.")
    caller_binding = current_binding()
    caller_policy = _current_execution_policy()
    caller_labels = current_execution_labels() if caller_binding is not None else {}
    resolved_id, _ = await app._resolve_public_session_authority(pin.session_id)
    if resolved_id != pin.session_id:
        raise _FirstDeliveryConflict("Session target resolved to another canonical session.")
    # A saved receipt can be delivered during handler grace. Enclosing and
    # task event deadlines still apply, even when no run can start.
    deadline = current_execution_deadline() if replay_only else new_run_execution_deadline()
    deadline.require_admission("run")
    refuse_run_after_task_cancellation()
    if not replay_only:
        admit_handler_run()
    if current_cancellation_requests():
        raise asyncio.CancelledError()
    try:
        election = await owner.elect_delivery(pin)
    except (_FirstDeliveryConflict, _FirstDeliveryUncertain):
        raise
    except Exception as exc:
        raise _FirstDeliveryUncertain("Exclusive delivery election failed.") from exc
    if type(election) is not _FirstDeliveryElection:
        raise _FirstDeliveryUncertain("Delivery election returned an invalid record.")
    if (
        current_binding() != caller_binding
        or _current_execution_policy() is not caller_policy
        or (caller_binding is not None and current_execution_labels() != caller_labels)
    ):
        raise ResourceAccessDenied()
    if not election.elected:
        return await _probe_first_text_delivery(app, pin=pin, preparation=election.preparation)
    if replay_only:
        raise _FirstDeliveryUncertain("Replay cannot submit a fresh election.")
    async with _runtime_owned_store_access():
        existing = await app.session_store.load(pin.session_id)
    if existing is not None:
        if caller_binding is not None and existing.invocation.resource_access != caller_binding:
            raise ResourceAccessDenied()
        raise _FirstDeliveryConflict(
            "Pinned root session already exists; refusing resume fallback."
        )

    if approval is not None:
        approval.require_current()
    request = _first_delivery_request(pin, labels=task_labels if caller_binding is None else None)
    handoff = _FirstDeliveryHandoff(
        app=app,
        owner=owner,
        pin=pin,
        election=election,
        message=request.messages[0],
        approval=approval,
        caller_binding=caller_binding,
        caller_policy=caller_policy,
        caller_labels=caller_labels,
    )
    stream = app._run_private(request, creation_handoff=handoff)
    await _drain_delivery(app, stream)
    return None


async def _deliver_first_text_run(
    app: CayuApp,
    owner: _FirstDeliveryOwner,
    *,
    pin: _FirstDeliveryPin,
    approval: _StandingApproval | None = None,
    task_labels: dict[str, str] | None = None,
    replay_only: bool = False,
) -> _FirstDeliveryProbeResult | None:
    """Elect once and drain the fresh root run under one admitted app operation.

    Fresh winners drain the projected stream and return ``None`` (which never
    implies completion, for example after a lost-reply CREATE replay). Non-elected
    duplicates probe read-only and return ``_FirstDeliveryProbeResult``.
    With ``replay_only``, the owner must only read an existing election.
    Intended for top-level managed workers; nested calls inheriting an active
    run fence for the same ``session_id`` are conservatively refused even across
    stores.
    """
    return await _deliver_first_text_run_admitted(
        app, owner, pin=pin, approval=approval, task_labels=task_labels, replay_only=replay_only
    )
