"""Let paused work continue after the application's execution profile changed.

A paused invocation keeps the execution profile it started with. These parts let
a pending tool approval adopt the current profile after an application upgrade
(most often a new Cayu version), and let an answered question or a due wake adopt
a change to Cayu alone:

- ``decide_pending_profile_adoption`` asks the application's
  ``ExecutionProfilePolicy`` (or the built-in rule for a Cayu-only change) whether
  the pending work may adopt the current profile, and records a refusal of an
  explicit request.
- ``require_paused_round_exposure`` refuses adoption when the paused round's
  frozen tool catalogue no longer matches the current agent's tools.
- ``revalidate_paused_tool_calls`` checks the paused calls again against the
  current tools and tool policy, so the approval still covers only the exact
  call and arguments it was requested for.
- ``prepare_adopting_continuation_command`` turns the claim into one typed
  admission that commits the adoption decision with the continued interaction.
- ``adopted_pause_profile_fingerprints`` names the profiles a question or a wake has
  moved to since it paused, whose own record keeps the profile it opened under.
- ``approval_deferred_component_classes`` names the classes an approved round's
  calls never read, so approving it compares them only before the model continues.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_metadata,
)
from cayu.approvals.tools import (
    PendingToolApproval,
    ToolApprovalProfileAdoptionRefused,
    ToolApprovalRequest,
    ToolPolicyEvidence,
)
from cayu.approvals.user_input import (
    PendingUserInput,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.budgets.base import copy_budget_policy
from cayu.events import EventType
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileComponentClass,
    ExecutionProfileDecision,
    ExecutionProfileDecisionKind,
    execution_profile_runtime_component,
)
from cayu.execution_units import ToolRoundIdentity
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import _execution_profile_admission as execution_profile_admission
from cayu.runtime import _execution_profile_continuation as execution_profile_continuation
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._approved_tool_arguments import _approval_authority
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._execution_profile_classification import ExecutionProfileClassifier
from cayu.runtime._fork_simulation import simulated_in
from cayu.runtime._invocation_lifecycle import (
    InvocationContext,
    invocation_checkpoint_state_sha256,
)
from cayu.runtime._tool_invocation.admission import (
    ToolInvocationAdmission,
    stored_taint_labels,
)
from cayu.runtime._tool_round_staging import _redactor_for_tool_calls
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionRejected,
    ExecutionProfileMigrationRequired,
)
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions._checkpoint_mutations import (
    RuntimePublicationMutation,
    runtime_publication_checkpoint_mutation,
)
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
    execution_profile_from_session_metadata,
)
from cayu.sessions._invocation_configuration import InvocationConfiguration
from cayu.sessions._invocation_lifecycle import (
    AdmitInvocationCommand,
    InvocationCheckpointPatch,
    RejectInvocationCommand,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.checkpoints import (
    ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,
    CHECKPOINT_SCHEMA_VERSION_KEY,
    INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import Session, SessionRuntimeIdentity, SessionStatus, copy_session
from cayu.sessions.store import SessionStore
from cayu.sessions.transcript_input import DeferredInteractionInput
from cayu.tools.exposure import (
    ResolvedToolExposureAuthority,
    tool_capability_ceiling_from_session_metadata,
    validate_resolved_tool_exposure_authority,
)
from cayu.tools.policy import ToolPolicyDecision
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.runtime._recovery_admission import _RecoveryInvocationSemantics

# Adoption moves the paused invocation to the current profile. A model target is
# changed only by an explicit ``ModelTarget`` resume at a clean boundary.
_NOT_ADOPTABLE_WHILE_PENDING = frozenset({ExecutionProfileComponentClass.PROVIDER_TARGET})

# What only the model request after the tool results reads: the system
# projection and the context. Loop policies and structured output are set by the
# approval request itself, so they stay compared while it can still be retried.
_MODEL_CONTEXT_CLASSES = frozenset(
    {
        ExecutionProfileComponentClass.DURABLE_SYSTEM_PROJECTION,
        ExecutionProfileComponentClass.CONTEXT_SELECTION,
        ExecutionProfileComponentClass.AUTOMATIC_RECALL,
        ExecutionProfileComponentClass.CONTEXT_COMPACTION,
        ExecutionProfileComponentClass.LIVE_STATE_PROJECTION,
    }
)
# The provider also serves a tool's auxiliary inference.
_MODEL_REQUEST_CLASSES = frozenset(
    {
        ExecutionProfileComponentClass.PROVIDER_TARGET,
        ExecutionProfileComponentClass.PROVIDER_ADAPTER,
        ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY,
    }
)
# Replaying a closed approval's settled failure runs no tool and no model request,
# so it defers every class an approval can defer when it is admitted.
CLOSED_APPROVAL_REPLAY_DEFERRED_CLASSES = _MODEL_CONTEXT_CLASSES | _MODEL_REQUEST_CLASSES


@dataclass(frozen=True)
class PendingProfileAdoption:
    """An accepted adoption for one paused invocation, not yet committed."""

    source: ActiveInvocationExecutionProfile
    target: ActiveInvocationExecutionProfile
    decision: ExecutionProfileDecision
    adopted_runtime_identity: SessionRuntimeIdentity | None
    configuration: InvocationConfiguration

    def at_run_epoch(self, run_epoch: int) -> PendingProfileAdoption:
        return replace(
            self,
            source=self.source.model_copy(update={"run_epoch": run_epoch}),
            target=self.target.model_copy(update={"run_epoch": run_epoch}),
        )


def tool_approval_adoption_request_fingerprint(
    request: ToolApprovalRequest,
    *,
    redactor: SecretRedactor,
) -> str | None:
    """Bind an approval's adoption idempotency key to the exact decision it settles."""

    intent = request.profile_adoption
    if intent is None:
        return None
    document = intent.model_dump(mode="json")
    redactor.require_no_secret_keys(
        document, field_name="profile_adoption", match_short_substrings=True
    )
    if redactor.redact_json_values(document) != document:
        raise ValueError("Execution-profile adoption audit fields contain a workload secret.")
    material = {
        "kind": "tool-approval",
        "session_id": request.session_id,
        "approval_id": request.approval_id,
        "tool_round_id": request.tool_round_id,
        "tool_call_id": request.tool_call_id,
        "resolution_request_digest": approval_support.approval_resolution_request_digest(request),
        "profile_adoption": document,
    }
    return sha256(
        canonical_durable_json_bytes(material, "tool_approval_profile_adoption")
    ).hexdigest()


async def decide_pending_profile_adoption(
    *,
    session: Session,
    plan: execution_profile_admission.ExecutionProfileContinuationPlan,
    semantics: _RecoveryInvocationSemantics,
    classifier: ExecutionProfileClassifier,
    intent: ExecutionProfileAdoptionIntent | None,
    adoption_request_fingerprint: str | None,
    session_store: SessionStore,
    event_writer: RuntimeEventWriter,
    registered_provider: runtime_records.RegisteredProvider,
) -> PendingProfileAdoption | None:
    """Decide whether paused work may continue under the current profile.

    Returns ``None`` when nothing changed or adoption is not available, so the
    caller keeps its strict continuation check. Raises after durably recording
    the refusal when the policy rejects an explicit ``intent``.
    """

    changed = plan.changed_component_classes
    source = plan.snapshot
    if (
        not changed
        or _NOT_ADOPTABLE_WHILE_PENDING.intersection(changed)
        or source.session_id != session.id
        # Only a released pause can be admitted again, here under a new profile.
        or source.run_epoch != session.run_epoch - 1
        or execution_profile_from_session_metadata(session.metadata) != source.profile
        or await session_store.load_active_model_completion_stage(session.id) is not None
    ):
        return None
    decision = await classifier.classify(
        session=session,
        expected_profile=source.profile,
        candidate_profile=plan.candidate_profile,
        changed_component_classes=changed,
        intent=intent,
        adoption_request_fingerprint=adoption_request_fingerprint,
        target_changed=False,
        target_provider_name=session.provider_name,
        target_model=session.model,
        provider_identity_supersedes_process_local=(
            execution_profile_admission.provider_identity_supersedes_process_local(
                expected_profile=source.profile,
                candidate_profile=plan.candidate_profile,
                registered_provider=registered_provider,
            )
        ),
    )
    if decision.kind is not ExecutionProfileDecisionKind.ADOPTED:
        # Compatible reuse can't move a paused invocation; the strict check decides.
        if intent is None or decision.kind not in {
            ExecutionProfileDecisionKind.MIGRATION_REQUIRED,
            ExecutionProfileDecisionKind.REJECTED,
        }:
            return None
        event_writer.prepare_exact_replay(decision.event)
        rejection = await session_store.apply_invocation_lifecycle_command(
            RejectInvocationCommand(
                session_id=session.id,
                expected_session_instance_id=session.instance_id,
                expected_statuses=(session.status,),
                expected_run_epoch=session.run_epoch,
                expected_profile=source.profile,
                candidate_profile=plan.candidate_profile,
                event=decision.event,
                decision=decision,
                expected_active_profile=source,
            )
        )
        if not rejection.replayed:
            await event_writer.fan_out_persisted([rejection.event])
        error_type = (
            ExecutionProfileMigrationRequired
            if decision.kind is ExecutionProfileDecisionKind.MIGRATION_REQUIRED
            else ExecutionProfileAdoptionRejected
        )
        raise error_type(
            session_id=session.id,
            expected_profile_fingerprint=source.profile.fingerprint,
            candidate_profile_fingerprint=plan.candidate_profile.fingerprint,
            changed_component_classes=changed,
            expected_profile=source.profile,
            candidate_profile=plan.candidate_profile,
            boundary="continuation",
            application_policy_configured=classifier.policy_identity is not None,
        )
    adopted_runtime_identity = None
    if ExecutionProfileComponentClass.RUNTIME in changed:
        # The same values the continuation used to build the candidate profile.
        adopted_runtime_identity = SessionRuntimeIdentity(
            runtime_name="cayu",
            runtime_version=execution_profile_continuation._runtime_version(),
            runtime_build_provenance=(
                execution_profile_continuation.current_runtime_build_provenance()
            ),
        )
        if plan.candidate_profile.component(
            ExecutionProfileComponentClass.RUNTIME
        ) != execution_profile_runtime_component(
            adopted_runtime_identity.runtime_name,
            adopted_runtime_identity.runtime_version,
            adopted_runtime_identity.runtime_build_provenance,
        ):
            return None
    event_writer.prepare_exact_replay(decision.event)
    return PendingProfileAdoption(
        source=source,
        target=source.model_copy(update={"profile": plan.candidate_profile}),
        decision=decision,
        adopted_runtime_identity=adopted_runtime_identity,
        # The published model step keeps its source fingerprint. Bind its authenticated
        # policy and the effective approval settings to the profile we are admitting.
        configuration=InvocationConfiguration(
            session_id=session.id,
            session_instance_id=session.instance_id,
            execution_profile_fingerprint=plan.candidate_profile.fingerprint,
            structured_output=semantics.structured_output,
            max_steps=semantics.max_steps,
            limits=semantics.limits,
            retry_policy=semantics.retry_policy,
            tool_completion=plan.tool_completion,
        ),
    )


async def adopted_pause_profile_fingerprints(
    session_store: SessionStore, session: Session, pending: PendingUserInput
) -> frozenset[str]:
    """Every profile ``pending``'s invocation has run under since it paused.

    The pause's opening and closing receipts bind the profile it opened under, so
    that record stays as it is when a continuation adopts another profile. The
    adoption is the decision its claim committed in the same transaction: follow
    those decisions back from the session's present profile. No turn starts while the
    session waits, so they are its newest ones.
    """

    paused = pending.execution_profile_fingerprint
    reached = await adopted_profile_fingerprints(
        session_store,
        session.id,
        execution_profile_from_session_metadata(session.metadata).fingerprint,
    )
    return reached if paused in reached else frozenset({paused})


async def adopted_profile_fingerprints(
    session_store: SessionStore, session_id: str, current: str
) -> frozenset[str]:
    """``current`` and every profile it was adopted from, one after the other."""

    reached = {current}
    query = EventQuery(
        session_id=session_id,
        event_type=EventType.SESSION_EXECUTION_PROFILE_DECIDED,
        order_by=EventOrder.SEQUENCE_DESC,
    )
    while True:
        records = await session_store.query_events(query)
        for record in records:
            payload = record.event.payload
            decision = payload.get("decision")
            if decision == ExecutionProfileDecisionKind.MIGRATION_REQUIRED.value:
                continue  # The session kept its profile, so this is no link of the chain.
            if (
                decision != ExecutionProfileDecisionKind.ADOPTED.value
                or payload["candidate_profile"]["fingerprint"] != current
            ):
                return frozenset(reached)
            current = payload["expected_profile"]["fingerprint"]
            reached.add(current)
        if len(records) < query.limit:
            return frozenset(reached)
        query = query.model_copy(update={"before_sequence": records[-1].sequence})


def approval_deferred_component_classes(
    approval: PendingToolApproval,
    registered_agent: runtime_records.RegisteredAgentState,
) -> frozenset[ExecutionProfileComponentClass]:
    """Profile classes that running an approved round's recorded calls never reads.

    Everything else (tools, policies, hooks, authorities, environment, budgets,
    limits, the runtime, and what the approval request sets) stays compared
    before the calls run. A call to a runtime-owned tool, or one that runs a
    child session, defers nothing: those can read the agent's context
    configuration. A tool with auxiliary inference
    sends its own model requests, so the provider classes stay compared too.
    """

    deferred = _MODEL_CONTEXT_CLASSES | _MODEL_REQUEST_CLASSES
    for call in approval.tool_calls:
        policy = approval_support.policy_result_from_pending_tool_call(call)
        if policy is not None and policy.decision is ToolPolicyDecision.DENY:
            continue
        registered_tool = registered_agent.tools.get(call.tool_name)
        if registered_tool is None or registered_tool.child_session_recovery is not None:
            return frozenset()
        if registered_tool.auxiliary_inference is not None:
            deferred = _MODEL_CONTEXT_CLASSES
    return deferred


def require_paused_round_exposure(
    tool_exposure: ResolvedToolExposureAuthority | None,
    registered_agent: runtime_records.RegisteredAgentState,
) -> None:
    """Refuse to settle a paused round whose tool catalogue no longer matches.

    The round froze the tools the model saw, and settling it either way (a
    denial still runs the round's allowed sibling calls) continues under that
    catalogue. After a tool was added, removed or redescribed it can only be
    settled by the application version that proposed it, so this is refused
    before any policy is asked or anything is claimed.
    """

    if tool_exposure is None:
        return
    try:
        validate_resolved_tool_exposure_authority(
            tool_exposure,
            registered_agent.tool_capabilities,
            catalogue_revision=registered_agent.tool_catalogue.revision,
        )
    except (TypeError, ValueError) as exc:
        raise ToolApprovalProfileAdoptionRefused(
            "The agent's tools were added, removed or redescribed since this call was "
            "proposed, so its paused round can't continue under the current application, "
            "whether approved or denied. Settle it with the application version that "
            "proposed it."
        ) from exc


@dataclass(frozen=True, slots=True)
class PausedCallRevalidationResult:
    """Read-only revalidation of a paused round's calls under the current profile."""

    refusals: dict[str, str]
    unchecked: frozenset[str] = frozenset()
    settled_call_ids: tuple[str, ...] = ()

    def on_grant_for(
        self,
        call_id: str,
        stored: Literal["eligible", "denied", "withheld"],
    ) -> Literal["eligible", "denied", "withheld", "refused", "unchecked"]:
        if stored != "eligible":
            return stored
        if call_id in self.refusals:
            return "refused"
        if call_id in self.unchecked:
            return "unchecked"
        return "eligible"


async def paused_call_adoption_refusals(
    *,
    approval: PendingToolApproval | PendingUserInput,
    request_metadata: dict[str, Any],
    recorded_call_ids: Collection[str],
    gating_arguments: dict[str, Any] | None,
    gating_reauthorized: bool,
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    admission: ToolInvocationAdmission,
    redactor: SecretRedactor,
    stop_on_first: bool = False,
    on_policy_error: Callable[[str], None] | None = None,
    dry_run: bool = False,
) -> dict[str, str]:
    """Return ``{tool_call_id: reason}`` for every paused call adoption would refuse.

    Each call that would still run is checked against the current tool and tool
    policy, read-only, with the paused round's own run context. A call allowed
    before must still be allowed; a call sent to approval must be allowed or need
    exactly the approval it got. Anything else stays pending for a person to deny
    so the agent can propose it again.

    When ``on_policy_error`` is given, an exception from a custom tool policy or
    planned-run check is reported through it per call instead of propagating, so
    read-only inbox and review inspection degrade that call to ``unchecked``.
    """

    pause_redactor = _redactor_for_tool_calls(
        redactor,
        registered_agent=registered_agent,
        tool_calls=[
            approval_support.tool_call_request_from_pending(pending)
            for pending in approval.tool_calls
        ],
    )
    taint_labels = stored_taint_labels(registered_agent, approval.tool_calls)
    refusals: dict[str, str] = {}
    for call in approval.tool_calls:
        original = approval_support.policy_result_from_pending_tool_call(call)
        if (
            call.tool_call_id in recorded_call_ids
            or pending_approval_reader.effective_tool_policy_evidence(call)
            is not ToolPolicyEvidence.AUTHORITATIVE
            or original is None
            or original.decision is ToolPolicyDecision.DENY
        ):
            continue
        name = call.tool_name
        refusal: str | None = None
        if (
            call.targeted_tool_grant_id is not None
            or call.model_tool_name is not None
            or call.targeted_tool_invocation is not None
            or call.targeted_tool_rejection is not None
        ):
            refusal = (
                f"The paused call to {name} came through a targeted tool grant, which is bound "
                "to the previous execution profile."
            )
        else:
            registered_tool = registered_agent.executable_tool(name)
            if registered_tool is None:
                refusal = f"The paused call's tool is no longer registered: {name}"
            elif registered_tool.child_session_recovery is not None:
                refusal = (
                    f"The paused call to {name} runs a child session, which keeps its own profile."
                )
        if refusal is not None:
            refusals[call.tool_call_id] = pause_redactor.redact_text(redactor.redact_text(refusal))
            if stop_on_first:
                return refusals
            continue
        arguments = call.arguments
        if call.tool_call_id == approval.tool_call_id:
            if gating_reauthorized:
                continue
            if gating_arguments is not None:
                arguments = gating_arguments
        tool_call = runtime_records.ToolCallRequest(
            id=call.tool_call_id,
            name=name,
            arguments=arguments,
            arguments_state=call.arguments_state if arguments is call.arguments else "finalized",
            planned_runs=call.planned_runs,
        )
        try:
            with_plan = type(approval) is PendingUserInput or await admission.plan_still_approved(
                registered_agent, tool_call
            )
            result = await admission.authorize(
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                tool_call=tool_call,
                request_metadata=request_metadata,
                taint_labels=taint_labels[call.tool_call_id],
                tool_round_id=approval.tool_round_id,
                recorded_scope=approval,
                dry_run=dry_run,
                reauthorization=True,
                # An approved call's start refuses another plan and tells the model to call again.
                # That is no reason to keep the approval waiting, so only the call is asked about.
                with_plan=with_plan,
            )
        except Exception:
            if on_policy_error is None:
                raise
            on_policy_error(call.tool_call_id)
            continue
        if result.decision is ToolPolicyDecision.ALLOW:
            continue
        if result.decision is ToolPolicyDecision.DENY:
            refusal = f"The current tool or tool policy refuses the paused call to {name}."
        else:
            reauthorized = copy_durable_metadata(pause_redactor.redact_json_values(result.metadata))
            if original.decision is not ToolPolicyDecision.REQUIRE_APPROVAL or _approval_authority(
                reauthorized
            ) != _approval_authority(original.metadata):
                refusal = (
                    f"The current tool policy needs approval for the paused call to {name} that "
                    "this approval did not cover."
                )
        if refusal is not None:
            refusals[call.tool_call_id] = pause_redactor.redact_text(redactor.redact_text(refusal))
            if stop_on_first:
                return refusals
    return refusals


async def revalidate_paused_tool_calls(
    *,
    approval: PendingToolApproval | PendingUserInput,
    request_metadata: dict[str, Any],
    recorded_call_ids: Collection[str],
    gating_arguments: dict[str, Any] | None,
    gating_reauthorized: bool,
    session: Session,
    invocation_context: InvocationContext,
    admission: ToolInvocationAdmission,
    redactor: SecretRedactor,
) -> None:
    """Refuse adoption unless every paused call would be authorized the same way now.

    ``gating_arguments`` are the arguments the approved call will actually run
    with when they differ from the proposal (an edit, possibly pinned by an
    earlier claim); ``gating_reauthorized`` says they were already checked
    against the current tool and policy. A question or a wake (``approval`` is a
    ``PendingUserInput``) passes it too: its gating call gets the answer and never runs.
    """

    refusals = await paused_call_adoption_refusals(
        approval=approval,
        request_metadata=request_metadata,
        recorded_call_ids=recorded_call_ids,
        gating_arguments=gating_arguments,
        gating_reauthorized=gating_reauthorized,
        session=session,
        registered_agent=invocation_context.registered_agent,
        registered_environment=invocation_context.registered_environment,
        admission=admission,
        redactor=redactor,
        stop_on_first=True,
    )
    for reason in refusals.values():
        raise ToolApprovalProfileAdoptionRefused(reason)


async def inspect_paused_call_adoption(
    *,
    session: Session,
    checkpoint: dict[str, Any] | None,
    profile_differs: bool,
    session_store: SessionStore,
    resolve_registered_agent: Callable[[str], runtime_records.RegisteredAgentState],
    resolve_registered_environment: Callable[
        [str | None], runtime_records.RegisteredEnvironment | None
    ],
    admission: ToolInvocationAdmission,
    redactor: SecretRedactor,
    expected_kind: Literal["approval", "question"] | None = None,
    expected_action_id: str | None = None,
) -> PausedCallRevalidationResult | None:
    """Read-only revalidation of a pending approval or question when the profile changed.

    Returns ``None`` immediately when the session's execution profile matches the
    current application (zero extra store reads or policy calls), or when the
    checkpoint no longer holds the expected pending action.
    """

    if not profile_differs or checkpoint is None:
        return None
    pending: PendingToolApproval | PendingUserInput | None = None
    request_metadata: dict[str, Any] = {}
    gating_arguments: dict[str, Any] | None = None
    gating_reauthorized = False
    try:
        if expected_kind in (None, "approval"):
            approval = pending_approval_reader.pending_approval_from_checkpoint(
                checkpoint, redactor=redactor
            )
            if approval is not None and (
                expected_action_id is None or approval.approval_id == expected_action_id
            ):
                approval, pending_round = (
                    approval_support._pending_approval_and_round_for_atomic_claim(
                        checkpoint,
                        approval_id=approval.approval_id,
                        tool_round_id=approval.tool_round_id,
                        gating_tool_call_id=approval.tool_call_id,
                        redactor=redactor,
                        runtime_session=session,
                    )
                )
                pending = approval
                request_metadata = pending_round.request_metadata
                intent = pending_approval_reader.approval_resolution_intent_from_checkpoint(
                    checkpoint, redactor=redactor
                )
                if intent is not None and intent.approved_arguments is not None:
                    gating_arguments = intent.approved_arguments.arguments
        if pending is None and expected_kind in (None, "question"):
            user_input, _ = user_input_lifecycle_authority_from_checkpoint(
                checkpoint,
                redactor=redactor,
                current_run_epoch=session.run_epoch,
                runtime_session=session,
            )
            if (
                user_input is not None
                and user_input.session_id == session.id
                and user_input.session_instance_id == session.instance_id
                and (expected_action_id is None or user_input.input_id == expected_action_id)
            ):
                pending = user_input
                gating_reauthorized = True
    except Exception:
        return None
    if pending is None:
        return None
    settled_ids = tuple(
        call.tool_call_id for call in pending_approval_reader.settled_calls(pending.tool_calls)
    )
    try:
        registered_agent = resolve_registered_agent(session.agent_name)
        registered_environment = resolve_registered_environment(session.environment_name)
    except Exception:
        return PausedCallRevalidationResult(
            refusals={},
            unchecked=frozenset(settled_ids),
            settled_call_ids=settled_ids,
        )
    recorded_call_ids: set[str] = set()
    try:
        events = await session_store.load_events(session.id)
    except Exception:
        events = []
    if isinstance(pending, PendingToolApproval):
        with contextlib.suppress(Exception):
            recorded_call_ids = set(
                approval_support.recorded_tool_outcomes(events=events, approval=pending)
            )
    else:
        simulated = simulated_in(session, registered_agent)
        with contextlib.suppress(Exception):
            recorded = approval_support.recorded_round_tool_outcomes(
                events=events,
                pending_calls=pending.tool_calls,
                input_id=pending.input_id,
                tool_round_identity=ToolRoundIdentity(
                    tool_round_id=pending.tool_round_id,
                    model_step_id=pending.model_step_id,
                    model_attempt_id=pending.model_attempt_id,
                ),
                staged_terminals=pending.staged_terminals,
                answered_by_runtime=simulated,
                started_again=set(),
            )
            recorded_call_ids = set(recorded)
        recorded_call_ids |= {call.tool_call_id for call in pending.tool_calls if simulated(call)}
    unchecked: set[str] = set()
    refusals = await paused_call_adoption_refusals(
        approval=pending,
        request_metadata=request_metadata,
        recorded_call_ids=recorded_call_ids,
        gating_arguments=gating_arguments,
        gating_reauthorized=gating_reauthorized,
        session=session,
        registered_agent=registered_agent,
        registered_environment=registered_environment,
        admission=admission,
        redactor=redactor,
        stop_on_first=False,
        on_policy_error=unchecked.add,
        dry_run=True,
    )
    return PausedCallRevalidationResult(
        refusals=refusals,
        unchecked=frozenset(unchecked),
        settled_call_ids=settled_ids,
    )


def coordinator_profile_differs(coordinator: Any, session: Any) -> bool:
    """Whether ``session``'s execution profile differs from ``coordinator`` (zero store reads)."""

    try:
        agent = coordinator._resolve_registered_agent(session.agent_name)
        provider = coordinator._resolve_registered_provider(session.provider_name)
        budget = copy_budget_policy(coordinator._resolve_budget_policy())
    except Exception:
        return True
    return coordinator._execution_profile_continuation.session_profile_differs(
        session=session,
        registered_agent=agent,
        registered_provider=provider,
        budget_policy=budget,
    )


async def coordinator_paused_call_adoption(
    coordinator: Any,
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    expected_kind: Literal["approval", "question"] | None = None,
    expected_action_id: str | None = None,
) -> PausedCallRevalidationResult | None:
    """Read-only paused-call revalidation using ``coordinator``'s registered collaborators."""

    return await inspect_paused_call_adoption(
        session=session,
        checkpoint=checkpoint,
        profile_differs=coordinator_profile_differs(coordinator, session),
        session_store=coordinator._session_store,
        resolve_registered_agent=coordinator._resolve_registered_agent,
        resolve_registered_environment=coordinator._resolve_registered_environment,
        admission=coordinator._tool_invocation.admission,
        redactor=coordinator._secret_redactor,
        expected_kind=expected_kind,
        expected_action_id=expected_action_id,
    )


def prepare_adopting_continuation_command(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    expected_statuses: set[SessionStatus] | frozenset[SessionStatus],
    checkpoint_transform: Callable[[Session, dict[str, Any] | None], dict[str, Any] | None],
    adoption: PendingProfileAdoption,
    deferred_input: DeferredInteractionInput | None,
) -> AdmitInvocationCommand:
    """Prepare the claim of a paused invocation that adopts a new profile.

    It is the admission counterpart of a recovery rebind: the same exact
    checkpoint snapshot and ordinary checkpoint patch, but the store installs the
    adopted profile and commits the decision, and the session's recorded profile
    and Cayu runtime identity, in the same transaction.
    """

    source_checkpoint = (
        None if checkpoint is None else copy_durable_json_object(checkpoint, "checkpoint")
    )
    expected = active_invocation_execution_profile_from_checkpoint(source_checkpoint)
    if (
        expected is None
        or expected != adoption.source
        or expected.run_epoch != session.run_epoch - 1
    ):
        raise SessionRunFenced("The paused invocation changed before it adopted a new profile.")
    if deferred_input is not None and deferred_input.interaction_id != expected.interaction_id:
        raise SessionRunFenced("Deferred input belongs to another interaction.")
    transformed = checkpoint_transform(
        copy_session(session),
        None if source_checkpoint is None else copy_durable_json_object(source_checkpoint, "c"),
    )
    desired = None if transformed is None else copy_durable_json_object(transformed, "checkpoint")
    target = adoption.target.model_copy(update={"run_epoch": session.run_epoch + 1})
    if active_invocation_execution_profile_from_checkpoint(desired) != target:
        raise ValueError("Profile adoption transform produced conflicting authority.")
    for key in (CHECKPOINT_SCHEMA_VERSION_KEY, INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY):
        if canonical_durable_json_bytes(
            None if source_checkpoint is None else source_checkpoint.get(key), key
        ) != canonical_durable_json_bytes(None if desired is None else desired.get(key), key):
            raise ValueError("Profile adoption transform attempted to mutate lifecycle authority.")
    mutation = runtime_publication_checkpoint_mutation(source_checkpoint, desired)
    return AdmitInvocationCommand(
        session_id=session.id,
        expected_session_instance_id=session.instance_id,
        expected_statuses=tuple(sorted(expected_statuses, key=str)),
        expected_run_epoch=session.run_epoch,
        expected_checkpoint_sha256=invocation_checkpoint_state_sha256(source_checkpoint),
        target_active_profile=target,
        configuration=adoption.configuration,
        checkpoint_patch=InvocationCheckpointPatch(
            mutation=RuntimePublicationMutation(
                operations=tuple(
                    operation
                    for operation in mutation.operations
                    if operation.key != ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY
                )
            )
        ),
        # Input deferred with this interaction stays deferred, unchanged.
        interaction_source_messages=(
            () if deferred_input is None else tuple(deferred_input.source_messages)
        ),
        defer_interaction_source=deferred_input is not None,
        tool_capability_ceiling=tool_capability_ceiling_from_session_metadata(session.metadata),
        continued_interaction_id=expected.interaction_id,
        execution_profile_decision=adoption.decision,
        adopted_runtime_identity=adoption.adopted_runtime_identity,
        expected_active_profile=expected,
    )


__all__ = [
    "CLOSED_APPROVAL_REPLAY_DEFERRED_CLASSES",
    "PendingProfileAdoption",
    "adopted_pause_profile_fingerprints",
    "adopted_profile_fingerprints",
    "approval_deferred_component_classes",
    "decide_pending_profile_adoption",
    "prepare_adopting_continuation_command",
    "require_paused_round_exposure",
    "revalidate_paused_tool_calls",
    "tool_approval_adoption_request_fingerprint",
]
