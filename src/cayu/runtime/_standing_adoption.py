"""Host-authorized deployment changes for one completed standing root only."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._resource_access_binding import ResourceExecutionBinding
from cayu._validation import canonical_durable_json_bytes, require_durable_clean_nonblank
from cayu.approvals.actors import ResolutionActor
from cayu.approvals.user_input import user_input_lifecycle_authority_from_checkpoint
from cayu.events import EventType
from cayu.execution_profiles import (
    ExecutionProfileAdmissionBoundary,
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfileDecisionKind,
    ExecutionProfileIdentityStrength,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyRequest,
    ExecutionProfilePolicyResult,
    changed_execution_profile_components,
    execution_profile_with_tool_capability_ceiling,
)
from cayu.execution_profiles import (
    ExecutionProfileComponentClass as Component,
)
from cayu.resource_access import _runtime_owned_store_access, current_binding
from cayu.runtime._delivery_outcome import (
    _CompletedDeliveryProof,
    _probe_original_interaction_completion,
)
from cayu.runtime._execution_profile_comparison import SessionExecutionProfileUnavailable
from cayu.runtime._execution_profile_continuation import _execution_profile_decision_event_id
from cayu.runtime._session_checkpoint_admission import _reject_unresumable_session_checkpoint
from cayu.runtime._session_run.profile_replay import _validate_replayed_profile_decision
from cayu.runtime.execution_profiles import ExecutionProfilePolicy
from cayu.sessions._completion_finalization import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    lost_run_owes_files,
)
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    execution_profile_from_session_metadata,
    session_execution_profiles,
)
from cayu.sessions._invocation_lifecycle import AdmitInvocationCommand, InvocationMutationResult
from cayu.sessions._paired_writes import unsettled_owed_decision
from cayu.sessions._session_continuation_store import require_continuation_selection_quiescence
from cayu.sessions._terminal_evidence import _SESSION_RUN_OPERATION_CHECKPOINT_KEY
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.messaging import SessionMessageQuery, SessionMessageQueueStatus
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.recovery import _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY
from cayu.tools.exposure import AllRegisteredToolsExposurePolicy, ToolCapabilityCeiling

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.collaboration.access import CollaborationAccessContext
    from cayu.runtime._settled_delivery import _SettledDeliveryHandoff, _SettledDeliveryPin


class _StandingPredecessorAdvanced(SessionRunFenced):
    """A later invocation has already acquired the pinned session."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _StandingEnrollment:
    """Trusted host record, retained separately from the incoming event."""

    scope: tuple[str, str, str, str]
    agent_name: str
    creation: _CompletedDeliveryProof
    source_catalogue: tuple[str, ...]
    source_ceiling: tuple[str, ...]
    source_profile: str
    excluded: tuple[str, ...]

    def validate(self, previous: _CompletedDeliveryProof) -> None:
        creation = self.creation
        catalogue, ceiling = set(self.source_catalogue), set(self.source_ceiling)
        if (
            creation.session_id != previous.session_id
            or creation.session_instance_id != previous.session_instance_id
            or creation.admitted_run_epoch != 1
            or not creation.valid_epochs()
            or not previous.valid_epochs()
            or (
                creation != previous
                and (
                    creation.interaction_id == previous.interaction_id
                    or creation.released_run_epoch >= previous.admitted_run_epoch
                )
            )
            or ceiling != catalogue.difference(self.excluded)
        ):
            raise PermissionError("Standing deployment lacks exact host enrollment.")

    def eligible_additions(self, names: tuple[str, ...]) -> tuple[str, ...]:
        known = set(self.source_catalogue).union(self.excluded)
        return tuple(name for name in names if name not in known)

    def target_ceiling(
        self, catalogue: tuple[str, ...], additions: tuple[str, ...]
    ) -> ToolCapabilityCeiling:
        if additions != self.eligible_additions(catalogue):
            raise PermissionError("Standing deployment cannot add unapproved tools.")
        allowed = set(self.source_ceiling).union(additions).difference(self.excluded)
        return ToolCapabilityCeiling(tool_names=tuple(n for n in catalogue if n in allowed))


@dataclass(frozen=True, slots=True, kw_only=True)
class _StandingDeployment(ExecutionProfilePolicy):
    """One trusted host grant. The host holds its revision lease through submission."""

    app: CayuApp
    scope: tuple[str, str, str, str]
    event_key: str
    pin: _SettledDeliveryPin
    previous: _CompletedDeliveryProof
    binding: ResourceExecutionBinding | None
    source_profile: str
    target_profile: str
    catalogue: tuple[str, ...]
    revision: str
    actor: ResolutionActor
    reason: str
    strict: bool
    is_current: Callable[[_StandingDeployment], bool]
    enrollment: _StandingEnrollment
    additions: tuple[str, ...] = ()

    def ceiling(self, session: Session) -> ToolCapabilityCeiling:
        prior = self.enrollment
        if (
            type(prior) is not _StandingEnrollment
            or prior.scope != self.scope
            or prior.agent_name != self.pin.agent_name
            or prior.creation.session_id != session.id
            or prior.creation.session_instance_id != session.instance_id
            or prior.source_profile != self.source_profile
            or prior.source_ceiling != session.tool_capability_ceiling.tool_names
        ):
            raise PermissionError("Standing deployment lacks exact host enrollment.")
        prior.validate(self.previous)
        return prior.target_ceiling(self.catalogue, self.additions)

    @property
    def identity(self) -> str:
        return "cayu:standing-deployment:v1"

    @property
    def grant_sha256(self) -> str:
        material = {
            "scope": list(self.scope),
            "creation": asdict(self.enrollment.creation),
            "source_catalogue": list(self.enrollment.source_catalogue),
            "source_ceiling": list(self.enrollment.source_ceiling),
            "excluded": list(self.enrollment.excluded),
            "additions": list(self.additions),
            "event": self.event_key,
            "intent": self.pin.intent_sha256,
            "previous": asdict(self.previous),
            "binding": None if self.binding is None else self.binding.model_dump(mode="json"),
            "source": self.source_profile,
            "target": self.target_profile,
            "catalogue": list(self.catalogue),
            "revision": self.revision,
            "actor": self.actor.model_dump(mode="json"),
            "reason": self.reason,
            "strict": self.strict,
        }
        return sha256(canonical_durable_json_bytes(material, "standing deployment")).hexdigest()

    @property
    def intent(self) -> ExecutionProfileAdoptionIntent:
        return ExecutionProfileAdoptionIntent(
            idempotency_key=f"standing:{self.grant_sha256}",
            requested_by=self.actor,
            reason=self.reason,
        )

    def require_current(self) -> None:
        if (
            self.strict is not False
            or current_binding() != self.binding
            or self.is_current(self) is not True
        ):
            raise PermissionError("Standing deployment is disabled or no longer authorized.")

    async def decide(self, request: ExecutionProfilePolicyRequest) -> ExecutionProfilePolicyResult:
        self.require_current()
        if (
            request.session_id != self.pin.session_id
            or request.intent != self.intent
            or request.expected_profile.fingerprint != self.source_profile
            or request.candidate_profile.fingerprint != self.target_profile
        ):
            raise PermissionError("Standing deployment profile changed.")
        return ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.ADOPT,
            authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
            reason="The host approved this exact standing tool deployment.",
        )

    def require_decision(self, command: AdmitInvocationCommand) -> str:
        decision = command.execution_profile_decision
        if (
            decision is None
            or decision.adoption_request_fingerprint is None
            or decision.kind is not ExecutionProfileDecisionKind.ADOPTED
            or decision.authority_decision is not ExecutionProfileAuthorityDecision.AUTHORIZED
            or decision.expected_profile.fingerprint != self.source_profile
            or decision.candidate_profile.fingerprint != self.target_profile
            or command.target_active_profile.profile.fingerprint != self.target_profile
            or decision.idempotency_identity != self.intent.idempotency_key
            or decision.actor != self.actor
            or decision.reason != self.reason
        ):
            raise PermissionError("Standing deployment lacks the approved admission decision.")
        return decision.adoption_request_fingerprint

    async def require_observed_decision(
        self, matched: InvocationMutationResult, *, adoption_request_fingerprint: str
    ) -> None:
        """Authenticate the grant against the decision committed with this admission."""
        intent = self.intent
        candidate = matched.active_profile.profile
        event_id, _ = _execution_profile_decision_event_id(
            session_id=self.pin.session_id,
            run_epoch=self.pin.expected_run_epoch,
            expected_profile=candidate,
            candidate_profile=candidate,
            intent=intent,
        )
        async with _runtime_owned_store_access():
            records = await self.app._runtime_session_store.query_events(
                EventQuery(session_id=self.pin.session_id, event_id=event_id, limit=1)
            )
        self.require_current()
        if not records or records[0].event.id != event_id:
            raise PermissionError("No matching standing adoption decision.")
        event = records[0].event
        # The acknowledged request includes the defaults in effect at admission.
        kind, source, _, _ = _validate_replayed_profile_decision(
            event=event,
            session=matched.session,
            candidate_profile=candidate,
            intent=intent,
            adoption_request_fingerprint=adoption_request_fingerprint,
        )
        if (
            event.type != EventType.SESSION_EXECUTION_PROFILE_DECIDED
            or kind is not ExecutionProfileDecisionKind.ADOPTED
            or event.payload["authority_decision"] != ExecutionProfileAuthorityDecision.AUTHORIZED
            or source.fingerprint != self.source_profile
            or candidate.fingerprint != self.target_profile
        ):
            raise PermissionError("Standing admission differs from the approved decision.")

    async def _recheck_epoch(
        self,
        context: CollaborationAccessContext | None,
        *,
        resume: _SettledDeliveryHandoff | None = None,
    ) -> None:
        from cayu.runtime._settled_delivery import _load_authorized_no_write_snapshot

        latest = await _load_authorized_no_write_snapshot(
            self.app, pin=self.pin, context=context, resume=resume
        )
        self.require_current()
        if latest is not None:
            self._check_epoch(latest[0])

    def _check_epoch(self, session: Session) -> None:
        if session.id != self.pin.session_id or session.instance_id != self.pin.session_instance_id:
            raise SessionRunFenced("Pinned standing session changed.")
        if session.run_epoch > self.pin.expected_run_epoch:
            raise _StandingPredecessorAdvanced("Standing predecessor advanced.")
        if session.run_epoch < self.pin.expected_run_epoch:
            raise SessionRunFenced("Standing predecessor epoch regressed.")

    async def require_ready(
        self,
        app: CayuApp,
        pin: _SettledDeliveryPin,
        context: CollaborationAccessContext | None,
        session: Session,
        checkpoint: dict[str, Any] | None,
        *,
        resume: _SettledDeliveryHandoff | None = None,
    ) -> Session:
        from cayu.runtime._settled_delivery import _load_authorized_no_write_snapshot

        if type(self.scope) is not tuple or len(self.scope) != 4:
            raise ValueError("Standing deployment requires store and caller scope.")
        for value in (*self.scope, self.event_key, self.revision):
            require_durable_clean_nonblank(value, "standing deployment scope")
        if (
            app is not self.app
            or pin != self.pin
            or session.parent_session_id is not None
            or session.invocation.resource_access != self.binding
            or self.previous.released_run_epoch != pin.expected_run_epoch
            or self.previous.session_instance_id != session.instance_id
            or self.previous.session_id != session.id
        ):
            raise PermissionError("Standing deployment requires its exact completed predecessor.")
        self.require_current()
        self._check_epoch(session)
        if session.status is not SessionStatus.COMPLETED:
            raise PermissionError("Standing deployment requires a completed predecessor.")
        store = app._runtime_session_store
        _reject_unresumable_session_checkpoint(session, checkpoint, redactor=app._secret_redactor)
        require_continuation_selection_quiescence(checkpoint, session=session)
        _, resolution = user_input_lifecycle_authority_from_checkpoint(
            checkpoint, current_run_epoch=session.run_epoch, runtime_session=session
        )
        if resolution is not None:
            raise PermissionError("Standing deployment cannot bypass a pending input resolution.")
        profiles = session_execution_profiles(
            session,
            checkpoint,
            model_completion_pending=await store.load_active_model_completion_stage(session.id)
            is not None,
        )
        active = active_invocation_execution_profile_from_checkpoint(checkpoint)
        expected = profiles.expected
        if (
            profiles.boundary is not ExecutionProfileAdmissionBoundary.RESUME
            or active is None
            or expected is None
            or expected.fingerprint != self.source_profile
            or (
                active.profile != expected
                and (
                    active.profile.runtime_build_provenance != expected.runtime_build_provenance
                    or changed_execution_profile_components(expected, active.profile)
                    != (Component.RUNTIME,)
                )
            )
            or unsettled_owed_decision(checkpoint) is not None
            or lost_run_owes_files(session.status, checkpoint)
            or any(
                key in (checkpoint or {})
                for key in (
                    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
                    _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY,
                    _SESSION_RUN_OPERATION_CHECKPOINT_KEY,
                )
            )
        ):
            raise PermissionError("Standing deployment requires a settled profile.")
        try:
            await store.validate_session_closure_admission(session.id)
        except ValueError as exc:
            # All native stores report a running target this way. Other closure
            # failures (for example unsettled side effects) must still propagate.
            if exc.args != ("Session closure requires a non-running target.",):
                raise
            await self._recheck_epoch(context, resume=resume)
            raise
        pending = await store.query_pending_actions_for_sessions([session.id])
        if pending.actions or pending.issues or pending.has_more:
            await self._recheck_epoch(context, resume=resume)
            raise PermissionError("Standing deployment cannot bypass pending actions.")
        cursor = None
        while True:
            page = await store.inspect_session_messages(
                SessionMessageQuery(session_id=session.id, cursor=cursor),
                expected_authorized_session_instance_id=session.instance_id,
            )
            if any(row.status in {None, SessionMessageQueueStatus.QUEUED} for row in page.records):
                raise PermissionError("Standing deployment cannot bypass queued input.")
            cursor = page.next_cursor
            if cursor is None:
                break

        verified_session: Session | None = None

        async def recheck():
            nonlocal verified_session
            latest = await _load_authorized_no_write_snapshot(
                app, pin=pin, context=context, resume=resume
            )
            if latest is None:
                return None
            self._check_epoch(latest[0])
            if latest[1] != checkpoint:
                return None
            verified_session = latest[0]
            return latest[0], latest[1]

        origin = self.previous.original_admission(checkpoint)
        # A compatible runtime can differ from the durable expectation. The
        # same admission must prove both the expected source and what ran.
        if (
            origin is None
            or execution_profile_from_session_metadata(origin.result_session.metadata) != expected
            or active
            != origin.active_profile.model_copy(update={"run_epoch": session.run_epoch - 1})
        ):
            raise PermissionError("Standing predecessor admission does not match its endpoint.")
        proof = await _probe_original_interaction_completion(
            app,
            session=session,
            checkpoint=checkpoint,
            active_profile=origin.active_profile,
            recheck_snapshot=recheck,
        )
        if proof is None or proof != self.previous or verified_session is None:
            raise PermissionError("Standing predecessor completion could not be verified.")
        self.require_current()
        return verified_session

    async def require_candidate(self, context: CollaborationAccessContext | None = None) -> None:
        agent = self.app._get_registered_agent(self.pin.agent_name)
        try:
            comparison = await self.app._compare_session_execution_profile(self.pin.session_id)
        except SessionExecutionProfileUnavailable:
            # The diagnostic reads session and checkpoint separately.
            await self._recheck_epoch(context)
            raise
        self._check_epoch(comparison.session)
        source = comparison.stored_profile
        ceiling = self.ceiling(comparison.session)
        target = execution_profile_with_tool_capability_ceiling(
            comparison.candidate_profile, ceiling.tool_names
        )
        changed = set(changed_execution_profile_components(source, target))
        tools = {Component.DIRECT_TOOLS, Component.TOOL_IMPLEMENTATIONS}
        if (
            (
                self.additions
                and type(agent.tool_exposure_policy) is not AllRegisteredToolsExposurePolicy
            )
            or agent.tool_discovery_mode is not None
            or agent.targeted_tool_mode is not None
            or agent.hosted_tools
            or comparison.session.environment_name is not None
            or agent.proposal_tool_names
            or agent.mcp_toolsets
            or comparison.not_compared
            or comparison.boundary is not ExecutionProfileAdmissionBoundary.RESUME
            or source.fingerprint != self.source_profile
            or target.fingerprint != self.target_profile
            or not changed & tools
            or changed
            - tools
            - {Component.TOOL_VIEW_GRANTS, Component.EFFECT_AUTHORITY, Component.RUNTIME}
            or any(
                profile.component(Component.TOOL_IMPLEMENTATIONS).strength
                in {
                    ExecutionProfileIdentityStrength.PROCESS_LOCAL,
                    ExecutionProfileIdentityStrength.UNAVAILABLE,
                }
                for profile in (source, target)
            )
            or tuple(tool.name for tool in agent.tool_capabilities) != self.catalogue
        ):
            raise PermissionError("Standing deployment requires an approved direct tool change.")
        self.require_current()
