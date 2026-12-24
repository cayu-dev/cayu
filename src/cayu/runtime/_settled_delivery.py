"""Private opt-in settled text resume delivery and coherent no-write admission probe.

A trusted application owner owns durable store/access/event-scoped election,
pin retention, and pre-submission preparation acknowledgement. Only the single
positively acknowledged fresh winner enters resume; duplicate, restarted, or
uncertain callers probe read-only and never execute again.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    require_durable_clean_nonblank,
)
from cayu.deadlines import current_execution_deadline
from cayu.messages import Message
from cayu.resource_access import (
    _current_execution_policy,
    current_binding,
    current_data_bounds,
    effective_bounds,
    require_dispatch,
)
from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
from cayu.runtime._continuation_deadline import (
    require_settled_resume_deadline,
    standing_turn_deadline,
)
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
from cayu.runtime._invocation_lifecycle import (
    InvocationContext,
    invocation_checkpoint_state_sha256,
)
from cayu.runtime._run_settlement import current_cancellation_requests
from cayu.runtime.application_lifecycle import _admitted_entrance, _tracked_entrance
from cayu.sessions._browser_control_checkpoint import browser_control_checkpoint_read_scope
from cayu.sessions._invocation_lifecycle import (
    AdmitInvocationCommand,
    InvocationLifecycleCommandConflict,
    InvocationMutationResult,
    invocation_admission_command_sha256,
    reconcile_invocation_admission_from_state,
    superseding_invocation_admission_digest_from_state,
)
from cayu.sessions._invocation_scope import _current_session_run_epoch
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import ResumeRequest

if TYPE_CHECKING:
    from cayu._resource_access_binding import ResourceExecutionBinding
    from cayu.applications import CayuApp
    from cayu.collaboration.access import CollaborationAccessContext
    from cayu.execution_profiles import ExecutionProfileAdoptionIntent
    from cayu.resource_access import ResourceAccessPolicy
    from cayu.runtime._standing_adoption import _StandingDeployment
    from cayu.standing_deployment import _StandingApproval


class _SettledDeliveryConflict(ValueError):
    """Target, intent, or session state conflicts with the immutable delivery pin."""


class _SettledDeliveryUncertain(RuntimeError):
    """Reservation or preparation acknowledgement was missing, ambiguous, or refused."""


class _SettledDeliveryProbeStatus(StrEnum):
    ADMITTED = "admitted"
    SUPERSEDED = "superseded"
    UNKNOWN = "unknown"


def _validate_target(session_id: str, instance_id: str, epoch: object) -> None:
    require_durable_clean_nonblank(session_id, "session_id")
    SessionInvocationBinding.validate_session_instance_id(instance_id)
    if type(epoch) is not int or not (0 <= epoch <= MAX_DURABLE_JSON_INTEGER):
        raise ValueError("expected_run_epoch must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class _SettledDeliveryPin:
    session_id: str
    session_instance_id: str
    expected_run_epoch: int
    agent_name: str
    text: str = field(repr=False)
    intent_sha256: str = ""

    def __post_init__(self) -> None:
        _validate_target(self.session_id, self.session_instance_id, self.expected_run_epoch)
        require_durable_clean_nonblank(self.agent_name, "agent_name")
        if type(self.text) is not str:
            raise TypeError("text must be a string.")
        body = {
            "schema": "cayu.settled-text-delivery-intent.v1",
            "session_id": self.session_id,
            "session_instance_id": self.session_instance_id,
            "expected_run_epoch": self.expected_run_epoch,
            "agent_name": self.agent_name,
            "message": Message.text("user", self.text).model_dump(mode="json"),
        }
        expected = sha256(canonical_durable_json_bytes(body, "settled delivery intent")).hexdigest()
        if not self.intent_sha256:
            object.__setattr__(self, "intent_sha256", expected)
        elif _require_sha256(self.intent_sha256, "intent_sha256") != expected:
            raise _SettledDeliveryConflict("Settled delivery intent digest does not match pin.")


@dataclass(frozen=True, slots=True)
class _SettledDeliveryPreparation:
    """Durable pre-submission evidence bound to pin intent and owner reservation (no plaintext)."""

    session_id: str
    session_instance_id: str
    expected_run_epoch: int
    intent_sha256: str
    reservation_id: str
    command_sha256: str
    profile_sha256: str
    interaction_id: str
    attempt_nonce: str
    adoption_request_fingerprint: str | None = None

    def __post_init__(self) -> None:
        _validate_target(self.session_id, self.session_instance_id, self.expected_run_epoch)
        _require_sha256(self.intent_sha256, "intent_sha256")
        require_durable_clean_nonblank(self.reservation_id, "reservation_id")
        require_durable_clean_nonblank(self.interaction_id, "interaction_id")
        require_durable_clean_nonblank(self.attempt_nonce, "attempt_nonce")
        _require_sha256(self.command_sha256, "command_sha256")
        _require_sha256(self.profile_sha256, "profile_sha256")
        if self.adoption_request_fingerprint is not None:
            _require_sha256(self.adoption_request_fingerprint, "adoption_request_fingerprint")


@dataclass(frozen=True, slots=True)
class _SettledDeliveryElection:
    elected: bool
    reservation_id: str
    attempt_nonce: str | None = None
    preparation: _SettledDeliveryPreparation | None = None

    def __post_init__(self) -> None:
        if type(self.elected) is not bool:
            raise _SettledDeliveryUncertain("Delivery election flag must be a strict boolean.")
        try:
            require_durable_clean_nonblank(self.reservation_id, "reservation_id")
        except (TypeError, ValueError) as exc:
            raise _SettledDeliveryUncertain(
                "Delivery election requires a valid reservation_id."
            ) from exc
        if self.elected:
            if self.preparation is not None:
                raise _SettledDeliveryUncertain(
                    "Fresh delivery election cannot carry a prior preparation."
                )
            if type(self.attempt_nonce) is not str:
                raise _SettledDeliveryUncertain(
                    "Fresh delivery election requires a nonblank attempt_nonce."
                )
            try:
                require_durable_clean_nonblank(self.attempt_nonce, "attempt_nonce")
            except (TypeError, ValueError) as exc:
                raise _SettledDeliveryUncertain(
                    "Fresh delivery election requires a nonblank attempt_nonce."
                ) from exc
        else:
            if self.attempt_nonce is not None:
                raise _SettledDeliveryUncertain(
                    "Non-elected delivery record cannot carry a fresh attempt_nonce."
                )
            if self.preparation is not None and (
                type(self.preparation) is not _SettledDeliveryPreparation
                or self.preparation.reservation_id != self.reservation_id
            ):
                raise _SettledDeliveryUncertain(
                    "Non-elected preparation must match its reservation_id."
                )


@dataclass(frozen=True, slots=True)
class _SettledDeliveryProbeResult:
    """Read-only admission classification with optional original-turn terminal proof."""

    status: _SettledDeliveryProbeStatus
    admitted_run_epoch: int | None = None
    interaction_id: str | None = None
    terminal: _CompletedDeliveryProof | _FailedDeliveryProof | None = None

    @property
    def completion(self) -> _CompletedDeliveryProof | None:
        return self.terminal if isinstance(self.terminal, _CompletedDeliveryProof) else None


class _SettledDeliveryOwner(Protocol):
    async def lookup_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection | None:
        """Read this scoped event without reserving it. Reject any conflicting pin."""
        ...

    async def elect_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection: ...

    async def acknowledge_preparation(
        self, election: _SettledDeliveryElection, preparation: _SettledDeliveryPreparation
    ) -> _SettledDeliveryPreparation: ...


@dataclass(frozen=True, slots=True)
class _SettledDeliveryHandoff:
    """Private _ResumeAdmissionHandoff acknowledging preparation before native apply.

    SessionEngine.resume calls prepare_admission outside its apply handler,
    then runs the ordinary configured-adapter submission with native
    cancellation baseline, task retention, _settle_lost_admission, and replay
    short-circuit. Abrupt process exit after commit can still leave a running
    turn, which a later probe classifies read-only without claiming completion.
    """

    app: CayuApp
    owner: _SettledDeliveryOwner
    pin: _SettledDeliveryPin
    election: _SettledDeliveryElection
    message: Message
    context: CollaborationAccessContext | None
    caller_binding: ResourceExecutionBinding | None
    caller_policy: ResourceAccessPolicy | None = field(repr=False)
    session_binding: ResourceExecutionBinding | None
    interaction_started_at: datetime
    deployment: _StandingDeployment | None = None
    approval: _StandingApproval | None = None
    standing_turn: bool = False
    interaction_id: str = field(default_factory=lambda: str(uuid4()))
    interaction_started_event_id: str = field(default_factory=lambda: str(uuid4()))
    run_operation_id: str = field(default_factory=lambda: str(uuid4()))
    model_transition_event_id: str = field(default_factory=lambda: str(uuid4()))

    async def after_admission(self, invocation: InvocationContext) -> None:
        invocation.require_runtime_authority()

    async def admit(
        self, command: AdmitInvocationCommand, invocation: InvocationContext
    ) -> InvocationMutationResult:
        del command, invocation
        raise AssertionError("Settled delivery submits through the ordinary resume apply path.")

    async def prepare_admission(
        self, command: AdmitInvocationCommand, invocation: InvocationContext
    ) -> None:
        invocation.require_runtime_authority()
        nonce = self.election.attempt_nonce
        if nonce is None:
            raise _SettledDeliveryUncertain("Elected delivery lacks an attempt nonce.")
        target = command.target_active_profile
        if (
            (command.session_id, command.expected_session_instance_id, command.expected_run_epoch)
            != (self.pin.session_id, self.pin.session_instance_id, self.pin.expected_run_epoch)
            or command.continued_interaction_id is not None
            or command.interaction_started_event is None
            or command.interaction_started_event.interaction_id != self.interaction_id
            or (target.session_id, target.run_epoch, target.interaction_id)
            != (self.pin.session_id, self.pin.expected_run_epoch + 1, self.interaction_id)
            or not _matches_delivery_source(
                self.app, self.pin.text, self.message, command.interaction_source_messages
            )
        ):
            raise _SettledDeliveryConflict("Prepared admission drifted from pinned target/intent.")
        adoption_request_fingerprint = None
        if self.deployment is not None:
            adoption_request_fingerprint = self.deployment.require_decision(command)
        if self.approval is not None:
            self.approval.require_submission(target.profile)
        prep = _SettledDeliveryPreparation(
            session_id=command.session_id,
            session_instance_id=command.expected_session_instance_id,
            expected_run_epoch=command.expected_run_epoch,
            intent_sha256=self.pin.intent_sha256,
            reservation_id=self.election.reservation_id,
            command_sha256=invocation_admission_command_sha256(command),
            profile_sha256=target.profile.fingerprint,
            interaction_id=self.interaction_id,
            attempt_nonce=nonce,
            adoption_request_fingerprint=adoption_request_fingerprint,
        )
        cancel_before_ack = current_cancellation_requests()
        try:
            ack = await self.owner.acknowledge_preparation(self.election, prep)
        except Exception as exc:
            raise _SettledDeliveryUncertain("Preparation acknowledgement failed.") from exc
        if type(ack) is not _SettledDeliveryPreparation or ack != prep:
            raise _SettledDeliveryUncertain("Preparation acknowledgement did not match evidence.")

        # Recheck live cancellation, deadline, dispatch/execution authority, and unchanged state
        # after awaiting the owner before handing off to ordinary store submission.
        cancel_after_ack = current_cancellation_requests()
        if cancel_after_ack > 0 or cancel_after_ack != cancel_before_ack:
            raise asyncio.CancelledError()
        current_execution_deadline().require_admission("resume")
        await require_dispatch()
        rechecked = await _load_authorized_no_write_snapshot(
            self.app, pin=self.pin, context=self.context, resume=self
        )
        rechecked_session, rechecked_checkpoint, _ = _require_completed_predecessor(
            rechecked, self.pin
        )
        if invocation_checkpoint_state_sha256(rechecked_checkpoint) != (
            command.expected_checkpoint_sha256
        ):
            raise SessionRunFenced("Session checkpoint changed during preparation acknowledgement.")
        if self.deployment is not None:
            latest = await self.deployment.require_ready(
                self.app,
                self.pin,
                self.context,
                rechecked_session,
                rechecked_checkpoint,
                resume=self,
            )
            self.deployment.require_decision(command)
            current_execution_deadline().require_admission("resume")
            await require_dispatch(require_inspection=True)
            # The stream dispatches under the app policy. A narrower caller
            # must still authorize the same session after that final await.
            if self.caller_binding is not None:
                if self.caller_policy is not self.app.resource_access_policy:
                    bounds = await effective_bounds(self.caller_binding, self.caller_policy)
                    bounds.require_action(latest, "inspect_state")
                    bounds.require_action(latest, "execute")
                if (
                    current_binding() != self.caller_binding
                    or self.caller_binding != self.session_binding
                ):
                    raise ResourceAccessDenied()
            if current_cancellation_requests():
                raise asyncio.CancelledError()
            current_execution_deadline().require_admission("resume")
            self.deployment.require_current()
        if self.approval is not None:
            self.approval.require_submission(command.target_active_profile.profile)
        if invocation_admission_command_sha256(command) != prep.command_sha256:
            raise _SettledDeliveryConflict(
                "Prepared admission command changed after acknowledgement."
            )


_Snapshot = tuple[Session, dict[str, Any] | None, str | None]


def _require_completed_predecessor(loaded: _Snapshot | None, pin: _SettledDeliveryPin) -> _Snapshot:
    if loaded is None or loaded[0].run_epoch != pin.expected_run_epoch:
        raise SessionRunFenced("Pinned session incarnation or predecessor epoch changed.")
    if loaded[0].status is not SessionStatus.COMPLETED:
        raise _SettledDeliveryConflict("Settled text delivery requires a completed predecessor.")
    return loaded


async def _load_authorized_no_write_snapshot(
    app: CayuApp,
    *,
    pin: _SettledDeliveryPin,
    context: CollaborationAccessContext | None,
    resume: _SettledDeliveryHandoff | None = None,
) -> _Snapshot | None:
    if _current_session_run_epoch(pin.session_id) is not None:
        raise _SettledDeliveryConflict(
            "Re-entrant settled delivery on a running session is denied."
        )
    resolved_id, store_resolved_id = await app._resolve_public_session_authority(pin.session_id)
    if resolved_id != pin.session_id:
        raise _SettledDeliveryConflict("Session target resolved to another canonical session.")
    active_bounds = await current_data_bounds()
    binding = current_binding()
    active_policy = _current_execution_policy()
    # guard_stream installs the stored binding for execution. Keep any active
    # read restrictions and re-resolve the original caller's inspection rights.
    caller = binding if resume is None else resume.caller_binding
    if resume is not None and binding != resume.session_binding:
        raise ResourceAccessDenied()
    inspections = [] if active_bounds is None else [active_bounds]
    caller_bounds = None
    if caller is not None:
        if caller != binding:
            raise ResourceAccessDenied()
        caller_policy = active_policy if resume is None else resume.caller_policy
        if active_bounds is None or active_policy is not app.resource_access_policy:
            inspections.append(await effective_bounds(caller, app.resource_access_policy))
        if caller_policy is not app.resource_access_policy:
            # A separate caller policy can impose tighter execution limits too.
            caller_bounds = active_bounds if active_policy is caller_policy else None
            if caller_bounds is None:
                caller_bounds = await effective_bounds(caller, caller_policy)
                inspections.append(caller_bounds)

    def validate_locked(locked: Session) -> None:
        for bounds in inspections:
            bounds.require_action(locked, "inspect_state")
        if caller_bounds is not None:
            caller_bounds.require_action(locked, "execute")
        if (
            binding is not None or resume is not None
        ) and binding != locked.invocation.resource_access:
            raise ResourceAccessDenied()
        if locked.instance_id != pin.session_instance_id:
            raise _DeliveryInstanceMismatch

    try:
        # Match the private checkpoint view hashed by native invocation admission.
        with browser_control_checkpoint_read_scope(resolved_id):
            session, checkpoint = await load_runtime_session_checkpoint_snapshot(
                app._runtime_session_store,
                resolved_id,
                persist_migration=False,
                validate_locked_session=validate_locked,
            )
    except _DeliveryInstanceMismatch:
        return None
    except KeyError:
        if inspections or binding is not None:
            raise ResourceAccessDenied() from None
        return None
    await app._require_participant_execution(session, context)
    if session.agent_name != pin.agent_name:
        raise _SettledDeliveryConflict("Session agent does not match pinned delivery target.")
    return session, checkpoint, store_resolved_id


@_tracked_entrance
async def _probe_settled_delivery_tracked(
    app: CayuApp,
    *,
    pin: _SettledDeliveryPin,
    preparation: _SettledDeliveryPreparation | None,
    context: CollaborationAccessContext | None = None,
    deployment: _StandingDeployment | None = None,
) -> _SettledDeliveryProbeResult:
    if preparation is not None and (
        type(preparation) is not _SettledDeliveryPreparation
        or (
            preparation.session_id,
            preparation.session_instance_id,
            preparation.expected_run_epoch,
            preparation.intent_sha256,
        )
        != (pin.session_id, pin.session_instance_id, pin.expected_run_epoch, pin.intent_sha256)
    ):
        raise _SettledDeliveryConflict("Preparation evidence conflicts with delivery pin.")
    loaded = await _load_authorized_no_write_snapshot(app, pin=pin, context=context)
    if loaded is None or preparation is None:
        return _SettledDeliveryProbeResult(_SettledDeliveryProbeStatus.UNKNOWN)
    session, checkpoint, _ = loaded
    sid, inst, epoch = pin.session_id, pin.session_instance_id, pin.expected_run_epoch
    try:
        sup = superseding_invocation_admission_digest_from_state(
            session,
            checkpoint,
            session_id=sid,
            session_instance_id=inst,
            expected_run_epoch=epoch,
            command_sha256=preparation.command_sha256,
        )
        if sup is not None:
            return _SettledDeliveryProbeResult(_SettledDeliveryProbeStatus.SUPERSEDED, epoch + 1)
        matched = reconcile_invocation_admission_from_state(
            session,
            checkpoint,
            session_id=sid,
            session_instance_id=inst,
            expected_run_epoch=epoch,
            command_sha256=preparation.command_sha256,
            profile_sha256=preparation.profile_sha256,
        )
    except (InvocationLifecycleCommandConflict, SessionRunFenced):
        return _SettledDeliveryProbeResult(_SettledDeliveryProbeStatus.UNKNOWN)
    if matched is None or matched.active_profile.interaction_id != preparation.interaction_id:
        return _SettledDeliveryProbeResult(_SettledDeliveryProbeStatus.UNKNOWN)

    async def recheck():
        refreshed = await _load_authorized_no_write_snapshot(app, pin=pin, context=context)
        if refreshed is None:
            return None
        r_session, r_checkpoint, _ = refreshed
        try:
            r_matched = reconcile_invocation_admission_from_state(
                r_session,
                r_checkpoint,
                session_id=sid,
                session_instance_id=inst,
                expected_run_epoch=epoch,
                command_sha256=preparation.command_sha256,
                profile_sha256=preparation.profile_sha256,
            )
        except (InvocationLifecycleCommandConflict, SessionRunFenced):
            return None
        if r_matched is None or r_matched.active_profile != matched.active_profile:
            return None
        return r_session, r_checkpoint

    if deployment is not None:
        if preparation.adoption_request_fingerprint is None:
            raise PermissionError("Standing admission lacks the approved request fingerprint.")
        await deployment.require_observed_decision(
            matched, adoption_request_fingerprint=preparation.adoption_request_fingerprint
        )
        if await recheck() is None:
            raise SessionRunFenced("Standing admission changed while verifying its decision.")

    terminal = await _probe_original_interaction_outcome(
        app,
        session=session,
        checkpoint=checkpoint,
        active_profile=matched.active_profile,
        recheck_snapshot=recheck,
    )
    return _SettledDeliveryProbeResult(
        _SettledDeliveryProbeStatus.ADMITTED, epoch + 1, preparation.interaction_id, terminal
    )


async def _probe_settled_delivery(
    app: CayuApp,
    *,
    pin: _SettledDeliveryPin,
    preparation: _SettledDeliveryPreparation | None,
    context: CollaborationAccessContext | None = None,
) -> _SettledDeliveryProbeResult:
    """Coherent no-write probe classifying exact admission, supersession, or unknown.

    Intended for top-level managed workers; nested calls inheriting an active
    run fence for the same ``session_id`` are conservatively refused even across
    stores.
    """
    return await _probe_settled_delivery_tracked(
        app, pin=pin, preparation=preparation, context=context
    )


def _settled_request(
    pin: _SettledDeliveryPin, intent: ExecutionProfileAdoptionIntent | None
) -> ResumeRequest:
    return ResumeRequest(
        profile_adoption=intent,
        session_id=pin.session_id,
        messages=[Message.text("user", pin.text)],
        expected_session_instance_id=pin.session_instance_id,
        expected_run_epoch=pin.expected_run_epoch,
    )


async def _observe_settled_delivery(
    app: CayuApp,
    pin: _SettledDeliveryPin,
    context: CollaborationAccessContext | None,
    deployment: _StandingDeployment | None,
    election: _SettledDeliveryElection,
) -> _SettledDeliveryProbeResult:
    if election.elected:
        raise _SettledDeliveryUncertain("A fresh election cannot be observed as a duplicate.")
    if deployment is not None:
        deployment.require_current()
        if (
            election.preparation is not None
            and election.preparation.profile_sha256 != deployment.target_profile
        ):
            raise _SettledDeliveryConflict(
                "Stored preparation differs from the approved deployment."
            )
    result = await _probe_settled_delivery_tracked(
        app, pin=pin, preparation=election.preparation, context=context, deployment=deployment
    )
    if deployment is not None:
        deployment.require_current()
    return result


@_admitted_entrance
async def _deliver_settled_text_resume_admitted(
    app: CayuApp,
    owner: _SettledDeliveryOwner,
    *,
    pin: _SettledDeliveryPin,
    context: CollaborationAccessContext | None = None,
    deployment: _StandingDeployment | None = None,
    approval: _StandingApproval | None = None,
    standing_turn: bool = False,
) -> _SettledDeliveryProbeResult | None:
    caller_binding = current_binding()
    caller_policy = _current_execution_policy()

    def require_caller() -> None:
        if current_binding() != caller_binding or _current_execution_policy() is not caller_policy:
            raise ResourceAccessDenied()
        if approval is not None:
            approval.require_current()

    def require_owner_access() -> None:
        require_caller()
        current_execution_deadline().require_admission("resume")
        if current_cancellation_requests():
            raise asyncio.CancelledError()
        if deployment is not None:
            deployment.require_current()

    async def observe(saved: _SettledDeliveryElection) -> _SettledDeliveryProbeResult:
        require_caller()
        result = await _observe_settled_delivery(app, pin, context, deployment, saved)
        require_caller()
        return result

    async def observe_advanced() -> _SettledDeliveryProbeResult:
        # An unrelated event can advance the same session. Never reserve on this path.
        latest = await _load_authorized_no_write_snapshot(app, pin=pin, context=context)
        require_owner_access()
        if (
            latest is None
            or latest[0].id != pin.session_id
            or latest[0].instance_id != pin.session_instance_id
            or latest[0].run_epoch <= pin.expected_run_epoch
        ):
            raise SessionRunFenced("Standing predecessor movement could not be confirmed.")
        if latest[0].invocation.resource_access != caller_binding:
            raise ResourceAccessDenied()
        saved = await owner.lookup_delivery(pin)
        if type(saved) is not _SettledDeliveryElection or saved.elected:
            raise SessionRunFenced("No saved standing delivery for the advanced predecessor.")
        return await observe(saved)

    preflight = await _load_authorized_no_write_snapshot(app, pin=pin, context=context)
    intent = None
    if deployment is not None:
        from cayu.runtime._standing_adoption import (
            _StandingDeployment,
            _StandingPredecessorAdvanced,
        )

        if type(deployment) is not _StandingDeployment:
            raise TypeError("Expected a trusted standing deployment.")
        if preflight is None:
            raise SessionRunFenced("Pinned standing session changed.")
        try:
            await deployment.require_ready(app, pin, context, preflight[0], preflight[1])
            await deployment.require_candidate(context)
        except _StandingPredecessorAdvanced:
            return await observe_advanced()
        # Validate the durable grant and audit fields before reserving the event.
        intent = deployment.intent
    current_execution_deadline().require_admission("resume")
    if standing_turn:
        # Unchanged standing turns can also race a winner after the public pin check.
        if preflight is not None and preflight[0].run_epoch > pin.expected_run_epoch:
            return await observe_advanced()
        session, checkpoint, _ = _require_completed_predecessor(preflight, pin)
        await standing_turn_deadline(app.session_store, session, checkpoint or {})
    elif (
        preflight is not None
        and preflight[0].run_epoch == pin.expected_run_epoch
        and preflight[0].status is SessionStatus.COMPLETED
    ):
        await require_settled_resume_deadline(app.session_store, preflight[0], preflight[1] or {})
    require_owner_access()
    try:
        election = await owner.elect_delivery(pin)
    except (_SettledDeliveryConflict, _SettledDeliveryUncertain):
        raise
    except Exception as exc:
        raise _SettledDeliveryUncertain("Exclusive delivery election failed.") from exc
    if type(election) is not _SettledDeliveryElection:
        raise _SettledDeliveryUncertain("Delivery election returned an invalid record.")
    if not election.elected:
        return await observe(election)
    require_caller()
    session, _, store_resolved_id = _require_completed_predecessor(preflight, pin)

    if deployment is not None:
        deployment.require_current()
    request = _settled_request(pin, intent)
    handoff = _SettledDeliveryHandoff(
        deployment=deployment,
        approval=approval,
        standing_turn=standing_turn,
        app=app,
        owner=owner,
        pin=pin,
        election=election,
        message=request.messages[0],
        context=context,
        caller_binding=caller_binding,
        caller_policy=caller_policy,
        session_binding=session.invocation.resource_access,
        interaction_started_at=app._clock(),
    )

    stream = app._resume_private(
        request,
        store_resolved_session_id=store_resolved_id,
        continuation_handoff=handoff,
        participant_context=context,
    )
    del request
    await _drain_delivery(app, stream)
    return None


async def _deliver_settled_text_resume(
    app: CayuApp,
    owner: _SettledDeliveryOwner,
    *,
    pin: _SettledDeliveryPin,
    context: CollaborationAccessContext | None = None,
    deployment: _StandingDeployment | None = None,
    approval: _StandingApproval | None = None,
    standing_turn: bool = False,
) -> _SettledDeliveryProbeResult | None:
    """Elect once under app admission; drain projected winner stream (None) or probe.

    Intended for top-level managed workers; nested calls inheriting an active
    run fence for the same ``session_id`` are conservatively refused even across
    stores.
    """
    return await _deliver_settled_text_resume_admitted(
        app,
        owner,
        pin=pin,
        context=context,
        deployment=deployment,
        approval=approval,
        standing_turn=standing_turn,
    )
