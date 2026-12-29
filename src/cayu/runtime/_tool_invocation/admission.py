"""Targeted tool admission, policy evaluation and durable approval pauses."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from cayu._validation import (
    copy_durable_json_object,
    copy_durable_json_value,
    copy_durable_metadata,
    copy_durable_record,
    copy_json_value,
    require_clean_nonblank,
    require_nonblank,
)
from cayu.agents import AgentSpec
from cayu.approvals.authorization_grants import APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY
from cayu.approvals.tools import (
    PendingToolApproval,
    PendingToolCallApproval,
    ToolPolicyEvidence,
    copy_pending_tool_approval,
)
from cayu.approvals.user_input import PendingUserInput
from cayu.budgets._run_limit_accounting import (
    pause_run_limit_accounting_context,
)
from cayu.budgets.base import (
    BudgetLimit,
    copy_request_budget_limits,
)
from cayu.budgets.run_limits import RunLimits, copy_run_limits
from cayu.context.structured_output import (
    StructuredOutputSpec,
    copy_structured_output_spec,
)
from cayu.context.thinking import ThinkingConfig
from cayu.events import (
    Event,
    EventType,
)
from cayu.execution_units import (
    ToolRoundIdentity,
    copy_tool_round_identity,
)
from cayu.knowledge.reliance import KNOWLEDGE_RELIANCE_CHECKPOINT_KEY, knowledge_reliance
from cayu.mcp.tools import McpToolAdapter
from cayu.messages import Message
from cayu.providers.retry_policy import RetryPolicy, copy_retry_policy
from cayu.runtime import _approval_publication as approval_publication
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime import _tool_round_recovery as tool_round_recovery
from cayu.runtime._approval_context import TAINT_SOURCE_EVENT_TYPES, approval_context, brings_taint
from cayu.runtime._durable_tool_round import (
    InterruptedToolRoundRequest as InterruptedToolRoundRequest,
)
from cayu.runtime._durable_tool_round import (
    _interrupted_tool_call_event as _interrupted_tool_call_event,
)
from cayu.runtime._durable_tool_round import (
    _interrupted_tool_call_outcome as _interrupted_tool_call_outcome,
)
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._fork_refusals import (
    FORK_ORPHANED_CALL_REFUSAL,
    fork_allowance_refusal,
)
from cayu.runtime._held_tool_call_stop import (
    ASKED_CHECKPOINT_KEY,
    still_asked_for,
    withdrawn,
)
from cayu.runtime._held_tool_calls import without_hold_marks
from cayu.runtime._interruption_coordinator import (
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
)
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.runtime._phase_timing import timed_phase
from cayu.runtime._session_queries import query_all_event_records
from cayu.runtime._tool_invocation.context import (
    _environment_name,
    _knowledge_store,
    _published_argument_presence,
    _workspace_id,
    _workspace_id_explicit,
)
from cayu.runtime._tool_invocation.hooks import (
    _redact_event_for_invocation,
)
from cayu.runtime._tool_invocation.planned_runs import (
    approved_plan_refusal,
    decide_with_plan,
    decision_strength,
    plans_runs,
)
from cayu.runtime._tool_round_staging import (
    _event_with_tool_round_authority,
    _redactor_for_tool_calls,
)
from cayu.runtime.public_authority import parse_public_authority_alias
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions._checkpoint_mutations import runtime_publication_checkpoint_value_digest
from cayu.sessions._checkpoint_secret_validation import (
    require_secret_free_durable_object as _require_secret_free_durable_object,
)
from cayu.sessions._tool_call_proposal_record import (
    session_held_tool_call,
    session_tool_call_proposal,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.fork_overlays import carries_fork_overlay
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tools.base import (
    ToolEffect,
)
from cayu.tools.catalogue import CALL_TOOL_NAME
from cayu.tools.commands import ExecCommandTool
from cayu.tools.discovery import (
    TOOL_DISCOVERY_REFERENCE_PREFIX,
    TOOL_DISCOVERY_VIEW_OPERATION_KEY,
    current_tool_discovery_view,
    discovered_tool_rejection_event,
    resolved_discovered_tool_invocation,
    tool_discovery_generation_id,
    tool_discovery_record_matches_descriptor,
    tool_discovery_reference_rejection_reason,
)
from cayu.tools.exposure import (
    ResolvedToolExposureAuthority,
    tool_capability_ceiling_from_session_metadata,
)
from cayu.tools.gateway import (
    CallToolEnvelope,
    rejected_targeted_tool_invocation,
    resolved_targeted_tool_invocation,
    tool_argument_validation_error,
    unresolved_gateway_rejection_event,
    validate_effective_tool_arguments,
)
from cayu.tools.gateway import arguments_sha256 as targeted_arguments_sha256
from cayu.tools.grants import (
    TARGETED_TOOL_REFERENCE_FIELD_NAME,
    TargetedToolUseDisposition,
    TargetedToolUseRejectionReason,
    TargetedToolUseRequest,
    targeted_tool_use_rejection_event,
    targeted_tool_use_rejection_reason,
    targeted_tool_view_generation_id,
)
from cayu.tools.patches import ApplyPatchTool
from cayu.tools.policy import (
    TOOL_POLICY_DRY_RUN_METADATA_KEY,
    TOOL_POLICY_REAUTHORIZATION_METADATA_KEY,
    TaintAwareToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
    metadata_with_taint_labels,
    taint_labels_from_metadata,
)
from cayu.tools.structured_commands import RunCommandTool
from cayu.tools.tool_runs import ToolPlace
from cayu.vaults.redaction import SecretRedactor


class ToolApprovalRequired(Exception):
    """Internal control signal for a durably checkpointed approval pause."""

    def __init__(self, approval: PendingToolApproval) -> None:
        super().__init__(f"Tool call requires approval: {approval.tool_name}")
        self.approval = copy_pending_tool_approval(approval)


_INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED = "tool_approval_required"
# Policy-request markers only the runtime sets (``authorize`` arguments); a value in
# request metadata, which callers and stored sessions supply, never reaches a policy.
_RUNTIME_POLICY_REQUEST_MARKERS = frozenset(
    {
        TOOL_POLICY_DRY_RUN_METADATA_KEY,
        TOOL_POLICY_REAUTHORIZATION_METADATA_KEY,
        APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY,
    }
)


def _require_matching_policy_round(
    *,
    pending_round: pending_rounds.PendingToolRound,
    tool_round_identity: ToolRoundIdentity,
    tool_calls: list[runtime_records.ToolCallRequest],
) -> None:
    if pending_rounds.pending_tool_round_identity(pending_round) != tool_round_identity:
        raise RuntimeError("Pending tool round identity changed before policy publication.")
    expected_calls = [runtime_records.copy_tool_call_request(call) for call in tool_calls]
    pending_calls = tool_round_recovery.pending_round_tool_calls(pending_round)
    if pending_calls != expected_calls:
        raise RuntimeError("Pending tool round calls changed before policy publication.")


def _planned_pending_tool_round(
    *,
    pending_round: pending_rounds.PendingToolRound,
    tool_calls: list[runtime_records.ToolCallRequest],
    policy_outcomes: list[runtime_records.ToolCallPolicyOutcome] | None,
    active_taint_by_id: Mapping[str, frozenset[str]],
    redactor: SecretRedactor,
    deferred_messages: list[Message] | None = None,
) -> pending_rounds.PendingToolRound:
    payload = pending_round.model_dump(mode="json")
    # Checkpoints written before policy-context versioning are valid while the
    # originating run is still evaluating their policy plan. Publishing a
    # freshly evaluated live-run plan, or a fail-closed ambiguous recovery
    # plan, is the authoritative migration boundary. Recovery preserves an
    # unversioned round only when every registered call already carries a
    # recognized durable policy decision.
    payload["policy_context_version"] = 1
    payload["policy_state"] = "planned"
    payload["tool_calls"] = [
        call.model_dump(mode="json")
        for call in approval_support.pending_tool_call_approvals(
            tool_calls=tool_calls,
            policy_outcomes=policy_outcomes,
            active_taint_by_id=active_taint_by_id,
            redactor=redactor,
        )
    ]
    if deferred_messages is not None:
        payload["deferred_messages"] = [
            message.model_dump(mode="json") for message in deferred_messages
        ]
    return pending_rounds.PendingToolRound.model_validate(payload)


def _copy_agent_spec(spec: AgentSpec) -> AgentSpec:
    if type(spec) is not AgentSpec:
        raise TypeError("Agent registration requires an AgentSpec.")
    return AgentSpec(
        name=spec.name,
        model=spec.model,
        provider_name=spec.provider_name,
        system_prompt=spec.system_prompt,
        workflow_tool_names=spec.workflow_tool_names,
        authoring_state=spec.authoring_state,
        metadata=copy_durable_metadata(spec.metadata),
        provider_options=copy_json_value(spec.provider_options, "provider_options"),
        thinking=spec.thinking,
    )


def _tool_effect(
    registered_agent: runtime_records.RegisteredAgentState,
    tool_call: runtime_records.ToolCallRequest,
) -> ToolEffect:
    registered_tool = registered_agent.executable_tool(tool_call.name)
    if registered_tool is None:
        return ToolEffect.EXTERNAL
    return registered_tool.effect


def _taint_policy(policy: ToolPolicy) -> TaintAwareToolPolicy | None:
    # Composition wrappers keep the downstream policy's protection; follow every
    # layer, including each route of a ToolPolicyRouter, which admits only one.
    from cayu.tools.policy_router import taint_policies

    found = taint_policies(policy)
    return found[0] if len(found) == 1 else None


def _policys_own(result: Any) -> ToolPolicyResult:
    """A policy's result, checked, without the marks only the runtime writes."""

    return without_hold_marks(tool_execution.validate_tool_policy_result(result))


def _ask_instead_of_holding(decided: ToolPolicyResult) -> ToolPolicyResult:
    """Require an approval where a call can't be held: a person decides either way."""

    if decided.decision is not ToolPolicyDecision.HOLD:
        return decided
    return decided.model_copy(update={"decision": ToolPolicyDecision.REQUIRE_APPROVAL})


def _ask_when_held(session: Session, decided: ToolPolicyResult) -> ToolPolicyResult:
    """Require an approval where the policy allows a call that another session held.

    The policy sees a new session here, and may allow what it held there. A tool that the
    approved call runs inside itself is covered by that approval, so it isn't asked for,
    and neither are the arguments a person changed while approving it.
    """

    if decided.decision is not ToolPolicyDecision.ALLOW or session_held_tool_call(session) is None:
        return decided
    return decided.model_copy(
        update={
            "decision": ToolPolicyDecision.REQUIRE_APPROVAL,
            "reason": decided.reason or "The call was held until a person approves it.",
        }
    )


_STOPPED_BEFORE_ASKED = (
    "Not run: the conversation that made this call was stopped before a person was asked."
)


# These built-ins own content-free command validation before effects.
# Their schemas are provider hints; replacing the preflight would lose
# selector/process denial codes and their repair instructions.
_SELF_VALIDATING_TOOLS = (ExecCommandTool, RunCommandTool, ApplyPatchTool)

_UNAVAILABLE_TOOL_ARGUMENTS_ERROR = (
    "Invalid arguments: the arguments were not a valid JSON object. "
    "Correct the call; approval cannot repair invalid arguments."
)


def unavailable_arguments_policy_result() -> ToolPolicyResult:
    """Return a fresh policy denial for a call whose wire arguments could not be decoded."""
    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=_UNAVAILABLE_TOOL_ARGUMENTS_ERROR,
        metadata={"reason": "invalid_arguments"},
    )


def _registered_tool_argument_error(
    registered_tool,
    arguments,
    *,
    arguments_state: Literal["finalized", "unavailable"] = "finalized",
):
    if registered_tool is None:
        return None
    if arguments_state == "unavailable":
        return _UNAVAILABLE_TOOL_ARGUMENTS_ERROR
    if isinstance(registered_tool.tool, _SELF_VALIDATING_TOOLS):
        return None
    error = tool_argument_validation_error(arguments, registered_tool.schema)
    return registered_tool.tool._argument_error(arguments) if error is None else error


_AMBIGUOUS_POLICY_RECOVERY_REASON = (
    "Tool policy planning was interrupted without a durable outcome; "
    "explicit approval is required before execution."
)

_AMBIGUOUS_POLICY_RECOVERY_METADATA = {
    "recovered": True,
    "policy_evaluation": "ambiguous",
}


class ToolInvocationAdmission:
    """Admit calls independently of execution, hooks and terminal publication."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        event_writer: RuntimeEventWriter,
        secret_redactor: SecretRedactor,
        clock: Callable[[], datetime],
        tool_timeout_seconds: float | None = None,
    ) -> None:
        self._session_store = session_store
        self._event_writer = event_writer
        self._secret_redactor = secret_redactor
        self._clock = clock
        self._tool_timeout_seconds = tool_timeout_seconds

    def _targeted_tool_use_request(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        interaction_id: str,
        task_id: str | None,
        tool_ref: str,
        tool_id: str,
        tool_name: str,
        descriptor_version: str,
        schema_fingerprint: str,
        model_step_id: str,
        outer_tool_call_id: str,
        arguments_digest: str,
        invocation_id: str,
    ) -> TargetedToolUseRequest:
        return TargetedToolUseRequest(
            tool_ref=tool_ref,
            session_id=session.id,
            interaction_id=interaction_id,
            generation_id=targeted_tool_view_generation_id(
                session_id=session.id,
                root_invocation_id=session.invocation.root_invocation_id,
            ),
            agent_name=registered_agent.spec.name,
            task_id=task_id,
            environment_name=_environment_name(registered_environment),
            principal=session.invocation.origin.subject,
            tenant=session.invocation.origin.tenant,
            catalogue_revision=registered_agent.tool_catalogue.revision,
            descriptor_version=descriptor_version,
            schema_fingerprint=schema_fingerprint,
            tool_id=tool_id,
            tool_name=tool_name,
            model_step_id=model_step_id,
            outer_tool_call_id=outer_tool_call_id,
            arguments_sha256=arguments_digest,
            invocation_id=invocation_id,
            expected_run_epoch=session.run_epoch,
        )

    @timed_phase("authorization")
    async def resolve_targeted_calls(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        pending_round: pending_rounds.PendingToolRound,
        invocation_context: InvocationContext | None = None,
    ) -> tuple[
        pending_rounds.PendingToolRound,
        list[runtime_records.ToolCallRequest],
        tuple[Event, ...],
    ]:
        """Resolve and durably bind dynamic-tool calls before policy evaluation."""

        if invocation_context is not None and (
            invocation_context.binding.session_id != session.id
            or registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
        ):
            raise RuntimeError("Targeted-tool resolution substituted frozen invocation authority.")

        source_calls = tool_round_recovery.pending_round_tool_calls(pending_round)
        if not any(
            call.name == CALL_TOOL_NAME
            or call.targeted_tool_grant_id is not None
            or call.targeted_tool_invocation is not None
            or call.targeted_tool_rejection is not None
            for call in source_calls
        ):
            return pending_round, source_calls, ()
        interaction_id = pending_round.interaction_id
        if interaction_id is None:
            raise RuntimeError("A pending dynamic-tool round has no interaction identity.")
        if pending_round.policy_state != "unplanned" and any(
            (call.name == CALL_TOOL_NAME or call.targeted_tool_grant_id is not None)
            and call.targeted_tool_invocation is None
            and call.targeted_tool_rejection is None
            for call in source_calls
        ):
            raise RuntimeError("An unresolved dynamic-tool call cannot carry a policy plan.")

        records = (
            ()
            if registered_agent.targeted_tool_mode is None
            else await self._session_store.list_targeted_tool_grants(
                session.id,
                interaction_id=interaction_id,
            )
        )
        records_by_ref = {record.tool_ref: record for record in records}
        records_by_id = {record.grant_id: record for record in records}
        if len(records_by_ref) != len(records) or len(records_by_id) != len(records):
            raise RuntimeError("Targeted grant state contains duplicate identities.")
        resolved_calls: list[runtime_records.ToolCallRequest] = []
        resolution_events: list[Event] = []
        identity = pending_rounds.pending_tool_round_identity(pending_round)
        observed_at = self._clock()
        capability_ceiling = tool_capability_ceiling_from_session_metadata(session.metadata)
        ceiling_names = frozenset(capability_ceiling.tool_names)
        discovery_view = None
        if registered_agent.tool_discovery_mode is not None:
            raw_discovery_view = await self._session_store.load_session_operation(
                session.id,
                TOOL_DISCOVERY_VIEW_OPERATION_KEY,
            )
            discovery_view = current_tool_discovery_view(
                raw_discovery_view,
                session_id=session.id,
                generation_id=tool_discovery_generation_id(
                    session_id=session.id,
                    root_invocation_id=session.invocation.root_invocation_id,
                ),
                agent_name=registered_agent.spec.name,
                catalogue=registered_agent.tool_catalogue,
                ceiling=capability_ceiling,
            )
        discovery_records_by_ref = (
            {}
            if discovery_view is None
            else {grant.tool_ref: grant for grant in discovery_view.grants}
        )
        discovery_records_by_id = (
            {}
            if discovery_view is None
            else {grant.grant_id: grant for grant in discovery_view.grants}
        )
        if len(discovery_records_by_id) != len(discovery_records_by_ref):
            raise RuntimeError("Tool discovery view contains duplicate grant identities.")

        async def publish_persisted(event: Event) -> None:
            delivered = await self._event_writer.fan_out_persisted([event])
            resolution_events.extend(delivered)

        async def publish_new(event: Event) -> None:
            resolution_events.append(await self._event_writer.emit(event))

        async def record_for_reference(tool_ref: str):
            record = records_by_ref.get(tool_ref)
            if record is not None:
                return record
            if registered_agent.targeted_tool_mode is None:
                return None
            try:
                parsed = parse_public_authority_alias(tool_ref)
            except (TypeError, ValueError):
                return None
            if parsed is None or parsed.field_name != TARGETED_TOOL_REFERENCE_FIELD_NAME:
                return None
            grant_id = await self._session_store.resolve_public_authority_alias(
                tool_ref,
                field_name=TARGETED_TOOL_REFERENCE_FIELD_NAME,
                scope_session_id=session.id,
            )
            return None if grant_id is None else records_by_id.get(grant_id)

        def invocation_id_for(call: runtime_records.ToolCallRequest) -> str:
            material = (
                f"{session.id}\x00{identity.tool_round_id}\x00{identity.model_step_id}\x00{call.id}"
            ).encode()
            return f"sha256:{hashlib.sha256(material).hexdigest()}"

        def rejected_call(
            call: runtime_records.ToolCallRequest,
            *,
            reason: TargetedToolUseRejectionReason,
            event: Event,
            dispatch_kind: Literal["gateway", "native"] = "gateway",
            model_tool_name: str = CALL_TOOL_NAME,
        ) -> runtime_records.ToolCallRequest:
            return runtime_records.ToolCallRequest(
                id=call.id,
                name=model_tool_name,
                arguments=copy_durable_json_value(call.transcript_arguments, "arguments"),
                arguments_state=call.arguments_state,
                targeted_tool_grant_id=call.targeted_tool_grant_id,
                model_tool_name=model_tool_name,
                targeted_tool_rejection=rejected_targeted_tool_invocation(
                    reason=reason,
                    event=event,
                    dispatch_kind=dispatch_kind,
                    model_tool_name=model_tool_name,
                ),
            )

        for call in source_calls:
            if call.targeted_tool_rejection is not None:
                resolved_calls.append(runtime_records.copy_tool_call_request(call))
                continue

            if call.targeted_tool_invocation is not None:
                invocation = call.targeted_tool_invocation
                record = (
                    await record_for_reference(invocation.tool_ref)
                    if invocation.dispatch_kind == "gateway" and invocation.tool_ref is not None
                    else records_by_id.get(invocation.grant_id)
                )
                discovered_record = (
                    discovery_records_by_ref.get(invocation.tool_ref)
                    if invocation.dispatch_kind == "gateway" and invocation.tool_ref is not None
                    else discovery_records_by_id.get(invocation.grant_id)
                )
                if record is None and discovered_record is not None:
                    try:
                        descriptor = registered_agent.tool_catalogue.descriptor_for_id(
                            discovered_record.tool_id
                        )
                    except KeyError:
                        descriptor = None
                    if (
                        discovered_record.grant_id != invocation.grant_id
                        or discovered_record.tool_id != invocation.tool_id
                        or discovered_record.tool_name != invocation.effective_tool_name
                        or discovered_record.catalogue_revision != invocation.catalogue_revision
                        or discovered_record.descriptor_version != invocation.descriptor_version
                        or discovered_record.schema_fingerprint != invocation.schema_fingerprint
                        or descriptor is None
                        or not tool_discovery_record_matches_descriptor(
                            discovered_record,
                            descriptor,
                        )
                        or not _tool_dispatch_authority_is_current(
                            registered_agent,
                            discovered_record.tool_name,
                        )
                        or descriptor.name not in ceiling_names
                        or invocation.session_id != session.id
                        or invocation.interaction_id != interaction_id
                        or invocation.model_step_id != identity.model_step_id
                        or invocation.outer_tool_call_id != call.id
                        or invocation.model_tool_name != call.model_tool_name
                        or (
                            invocation.dispatch_kind == "native"
                            and (
                                invocation.tool_ref is not None
                                or call.model_tool_name != discovered_record.tool_name
                            )
                        )
                        or targeted_arguments_sha256(call.arguments) != invocation.arguments_sha256
                    ):
                        raise RuntimeError(
                            "Resolved discovered-tool checkpoint conflicts with view state."
                        )
                    resolved_calls.append(runtime_records.copy_tool_call_request(call))
                    continue
                if (
                    record is None
                    or record.grant_id != invocation.grant_id
                    or record.tool_id != invocation.tool_id
                    or record.tool_name != invocation.effective_tool_name
                    or record.catalogue_revision != invocation.catalogue_revision
                    or record.descriptor_version != invocation.descriptor_version
                    or record.schema_fingerprint != invocation.schema_fingerprint
                    or invocation.session_id != session.id
                    or invocation.interaction_id != interaction_id
                    or invocation.model_step_id != identity.model_step_id
                    or invocation.outer_tool_call_id != call.id
                    or invocation.model_tool_name != call.model_tool_name
                    or targeted_arguments_sha256(call.arguments) != invocation.arguments_sha256
                ):
                    raise RuntimeError(
                        "Resolved targeted-tool checkpoint conflicts with grant state."
                    )
                if not _tool_dispatch_authority_is_current(
                    registered_agent,
                    invocation.effective_tool_name,
                ):
                    raise RuntimeError(
                        "Resolved targeted-tool checkpoint lost live dispatch authority."
                    )
                request = self._targeted_tool_use_request(
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    interaction_id=interaction_id,
                    task_id=pending_round.task_id,
                    tool_ref=record.tool_ref,
                    tool_id=record.tool_id,
                    tool_name=record.tool_name,
                    descriptor_version=record.descriptor_version,
                    schema_fingerprint=record.schema_fingerprint,
                    model_step_id=identity.model_step_id,
                    outer_tool_call_id=call.id,
                    arguments_digest=invocation.arguments_sha256,
                    invocation_id=invocation.invocation_id,
                )
                result = await self._session_store.bind_targeted_tool_grant_use(
                    request,
                    observed_at=observed_at,
                )
                if result.event is None:
                    raise RuntimeError("Targeted tool rejoin returned no event evidence.")
                await publish_persisted(result.event)
                if result.disposition is TargetedToolUseDisposition.REJECTED:
                    if result.reason is None:
                        raise RuntimeError("Targeted tool rejoin rejection lost its reason.")
                    resolved_calls.append(
                        rejected_call(
                            call,
                            reason=result.reason,
                            event=result.event,
                            dispatch_kind=invocation.dispatch_kind,
                            model_tool_name=invocation.model_tool_name,
                        )
                    )
                    continue
                if (
                    result.disposition is not TargetedToolUseDisposition.REJOINED
                    or result.binding is None
                    or result.binding.use_id != invocation.use_id
                ):
                    raise RuntimeError(
                        "Resolved targeted-tool checkpoint did not rejoin its binding."
                    )
                resolved_calls.append(runtime_records.copy_tool_call_request(call))
                continue

            if call.name != CALL_TOOL_NAME and call.targeted_tool_grant_id is None:
                resolved_calls.append(runtime_records.copy_tool_call_request(call))
                continue

            invocation_id = invocation_id_for(call)
            dispatch_kind: Literal["gateway", "native"]
            model_tool_name = call.name
            tool_ref: str | None
            effective_arguments: dict[str, Any]
            discovered_record = None
            if call.name == CALL_TOOL_NAME:
                dispatch_kind = "gateway"
                raw_digest = targeted_arguments_sha256(call.arguments)
                try:
                    envelope = CallToolEnvelope.model_validate(call.arguments)
                except (TypeError, ValueError):
                    event = unresolved_gateway_rejection_event(
                        session_id=session.id,
                        interaction_id=interaction_id,
                        agent_name=registered_agent.spec.name,
                        environment_name=_environment_name(registered_environment),
                        model_step_id=identity.model_step_id,
                        outer_tool_call_id=call.id,
                        arguments_digest=raw_digest,
                        reason=TargetedToolUseRejectionReason.MALFORMED,
                        timestamp=observed_at,
                    )
                    await publish_new(event)
                    resolved_calls.append(
                        rejected_call(
                            call,
                            reason=TargetedToolUseRejectionReason.MALFORMED,
                            event=event,
                        )
                    )
                    continue
                tool_ref = envelope.tool_ref
                effective_arguments = envelope.arguments
                selected_grant_id = call.targeted_tool_grant_id
                if selected_grant_id is None:
                    record = await record_for_reference(envelope.tool_ref)
                    if record is None:
                        discovered_record = discovery_records_by_ref.get(envelope.tool_ref)
                else:
                    record = records_by_id.get(selected_grant_id)
                    resolved_grant_id = await self._session_store.resolve_public_authority_alias(
                        envelope.tool_ref,
                        field_name="tool_ref",
                        scope_session_id=session.id,
                    )
                    if record is None or resolved_grant_id != selected_grant_id:
                        raise RuntimeError(
                            "Runtime-selected call_tool reference conflicts with durable grant "
                            "state."
                        )
            else:
                dispatch_kind = "native"
                selected_grant_id = call.targeted_tool_grant_id
                if selected_grant_id is None:  # pragma: no cover - branch condition invariant
                    raise AssertionError("Native dynamic-tool call lost its grant selection.")
                record = records_by_id.get(selected_grant_id)
                if record is None:
                    discovered_record = discovery_records_by_id.get(selected_grant_id)
                if record is not None and record.tool_name != call.name:
                    raise RuntimeError(
                        "Runtime-selected native tool conflicts with durable grant state."
                    )
                if discovered_record is not None and discovered_record.tool_name != call.name:
                    raise RuntimeError(
                        "Runtime-selected native discovery tool conflicts with durable view state."
                    )
                tool_ref = None
                effective_arguments = copy_durable_json_value(call.arguments, "arguments")
            if discovered_record is not None:
                try:
                    descriptor = registered_agent.tool_catalogue.descriptor_for_id(
                        discovered_record.tool_id
                    )
                except KeyError:
                    descriptor = None
                rejection_reason = None
                if discovered_record.tool_name not in ceiling_names:
                    rejection_reason = TargetedToolUseRejectionReason.OUT_OF_CEILING
                elif (
                    descriptor is None
                    or discovered_record.catalogue_revision
                    != registered_agent.tool_catalogue.revision
                    or not tool_discovery_record_matches_descriptor(
                        discovered_record,
                        descriptor,
                    )
                    or not _tool_dispatch_authority_is_current(
                        registered_agent,
                        discovered_record.tool_name,
                    )
                ):
                    rejection_reason = TargetedToolUseRejectionReason.CATALOGUE_DRIFT
                elif call.arguments_state == "unavailable" or not validate_effective_tool_arguments(
                    effective_arguments,
                    descriptor.input_schema_copy(),
                ):
                    rejection_reason = TargetedToolUseRejectionReason.INVALID_ARGUMENTS
                arguments_digest = targeted_arguments_sha256(effective_arguments)
                if rejection_reason is not None:
                    event = discovered_tool_rejection_event(
                        session_id=session.id,
                        interaction_id=interaction_id,
                        agent_name=registered_agent.spec.name,
                        environment_name=_environment_name(registered_environment),
                        model_step_id=identity.model_step_id,
                        outer_tool_call_id=call.id,
                        arguments_sha256=arguments_digest,
                        reason=rejection_reason,
                        timestamp=observed_at,
                    )
                    await publish_new(event)
                    resolved_calls.append(
                        rejected_call(
                            call,
                            reason=rejection_reason,
                            event=event,
                            dispatch_kind=dispatch_kind,
                            model_tool_name=model_tool_name,
                        )
                    )
                    continue
                resolved_calls.append(
                    runtime_records.ToolCallRequest(
                        id=call.id,
                        name=discovered_record.tool_name,
                        arguments=copy_durable_json_value(effective_arguments, "arguments"),
                        model_tool_name=model_tool_name,
                        targeted_tool_invocation=resolved_discovered_tool_invocation(
                            record=discovered_record,
                            session_id=session.id,
                            interaction_id=interaction_id,
                            model_step_id=identity.model_step_id,
                            outer_tool_call_id=call.id,
                            arguments_sha256=arguments_digest,
                            invocation_id=invocation_id,
                            dispatch_kind=dispatch_kind,
                            model_tool_name=model_tool_name,
                        ),
                    )
                )
                continue
            if record is None:
                if dispatch_kind != "gateway" or tool_ref is None:
                    raise RuntimeError("Native dynamic-tool projection lost its durable grant.")
                if registered_agent.tool_discovery_mode is not None and (
                    registered_agent.targeted_tool_mode is None
                    or tool_ref.startswith(TOOL_DISCOVERY_REFERENCE_PREFIX)
                ):
                    arguments_digest = targeted_arguments_sha256(effective_arguments)
                    rejection_reason = tool_discovery_reference_rejection_reason(tool_ref)
                    event = discovered_tool_rejection_event(
                        session_id=session.id,
                        interaction_id=interaction_id,
                        agent_name=registered_agent.spec.name,
                        environment_name=_environment_name(registered_environment),
                        model_step_id=identity.model_step_id,
                        outer_tool_call_id=call.id,
                        arguments_sha256=arguments_digest,
                        reason=rejection_reason,
                        timestamp=observed_at,
                    )
                    await publish_new(event)
                    resolved_calls.append(
                        rejected_call(
                            call,
                            reason=rejection_reason,
                            event=event,
                        )
                    )
                    continue
                request = self._targeted_tool_use_request(
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    interaction_id=interaction_id,
                    task_id=pending_round.task_id,
                    tool_ref=tool_ref,
                    tool_id="cayu:unresolved-targeted-reference",
                    tool_name=CALL_TOOL_NAME,
                    descriptor_version=f"sha256:{'0' * 64}",
                    schema_fingerprint=f"sha256:{'0' * 64}",
                    model_step_id=identity.model_step_id,
                    outer_tool_call_id=call.id,
                    arguments_digest=targeted_arguments_sha256(effective_arguments),
                    invocation_id=invocation_id,
                )
                result = await self._session_store.bind_targeted_tool_grant_use(
                    request,
                    observed_at=observed_at,
                )
                if (
                    result.disposition is not TargetedToolUseDisposition.REJECTED
                    or result.reason is None
                    or result.event is None
                ):
                    raise RuntimeError("Unknown call_tool reference unexpectedly resolved.")
                await publish_persisted(result.event)
                resolved_calls.append(rejected_call(call, reason=result.reason, event=result.event))
                continue

            try:
                descriptor = registered_agent.tool_catalogue.descriptor_for_id(record.tool_id)
            except KeyError:
                descriptor = None
            arguments_digest = targeted_arguments_sha256(effective_arguments)
            request = self._targeted_tool_use_request(
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                interaction_id=interaction_id,
                task_id=pending_round.task_id,
                tool_ref=record.tool_ref,
                tool_id=(record.tool_id if descriptor is None else descriptor.tool_id),
                tool_name=(record.tool_name if descriptor is None else descriptor.name),
                descriptor_version=(
                    record.descriptor_version if descriptor is None else descriptor.version
                ),
                schema_fingerprint=(
                    record.schema_fingerprint
                    if descriptor is None
                    else descriptor.schema_fingerprint
                ),
                model_step_id=identity.model_step_id,
                outer_tool_call_id=call.id,
                arguments_digest=arguments_digest,
                invocation_id=invocation_id,
            )
            preflight_reason = targeted_tool_use_rejection_reason(
                record,
                request,
                observed_at=observed_at,
            )
            explicit_rejection = None
            if record.tool_name not in ceiling_names:
                explicit_rejection = TargetedToolUseRejectionReason.OUT_OF_CEILING
            elif descriptor is None or not _tool_dispatch_authority_is_current(
                registered_agent,
                descriptor.name,
            ):
                explicit_rejection = TargetedToolUseRejectionReason.CATALOGUE_DRIFT
            if explicit_rejection is not None:
                event = targeted_tool_use_rejection_event(
                    record,
                    request,
                    reason=explicit_rejection,
                    timestamp=observed_at,
                )
                await publish_new(event)
                resolved_calls.append(
                    rejected_call(
                        call,
                        reason=explicit_rejection,
                        event=event,
                        dispatch_kind=dispatch_kind,
                        model_tool_name=model_tool_name,
                    )
                )
                continue
            if preflight_reason is not None:
                result = await self._session_store.bind_targeted_tool_grant_use(
                    request,
                    observed_at=observed_at,
                )
                if (
                    result.disposition is not TargetedToolUseDisposition.REJECTED
                    or result.reason is None
                    or result.event is None
                ):
                    raise RuntimeError("Rejected targeted-tool preflight unexpectedly bound.")
                await publish_persisted(result.event)
                resolved_calls.append(
                    rejected_call(
                        call,
                        reason=result.reason,
                        event=result.event,
                        dispatch_kind=dispatch_kind,
                        model_tool_name=model_tool_name,
                    )
                )
                continue
            if descriptor is None:  # pragma: no cover - explicit rejection above
                raise AssertionError("Callable targeted grant lost its registered descriptor.")
            if call.arguments_state == "unavailable" or not validate_effective_tool_arguments(
                effective_arguments,
                descriptor.input_schema_copy(),
            ):
                event = targeted_tool_use_rejection_event(
                    record,
                    request,
                    reason=TargetedToolUseRejectionReason.INVALID_ARGUMENTS,
                    timestamp=observed_at,
                )
                await publish_new(event)
                resolved_calls.append(
                    rejected_call(
                        call,
                        reason=TargetedToolUseRejectionReason.INVALID_ARGUMENTS,
                        event=event,
                        dispatch_kind=dispatch_kind,
                        model_tool_name=model_tool_name,
                    )
                )
                continue

            result = await self._session_store.bind_targeted_tool_grant_use(
                request,
                observed_at=observed_at,
            )
            if result.event is None:
                raise RuntimeError("Targeted tool binding returned no event evidence.")
            await publish_persisted(result.event)
            if result.disposition is TargetedToolUseDisposition.REJECTED:
                if result.reason is None:
                    raise RuntimeError("Targeted tool binding rejection lost its reason.")
                resolved_calls.append(
                    rejected_call(
                        call,
                        reason=result.reason,
                        event=result.event,
                        dispatch_kind=dispatch_kind,
                        model_tool_name=model_tool_name,
                    )
                )
                continue
            if result.grant is None or result.binding is None:
                raise RuntimeError("Targeted tool binding returned incomplete authority.")
            resolved_calls.append(
                runtime_records.ToolCallRequest(
                    id=call.id,
                    name=result.grant.tool_name,
                    arguments=copy_durable_json_value(effective_arguments, "arguments"),
                    targeted_tool_grant_id=call.targeted_tool_grant_id,
                    model_tool_name=model_tool_name,
                    targeted_tool_invocation=resolved_targeted_tool_invocation(
                        record=result.grant,
                        binding=result.binding,
                        tool_ref=tool_ref,
                        dispatch_kind=dispatch_kind,
                        model_tool_name=model_tool_name,
                    ),
                )
            )

        if resolved_calls == source_calls:
            return pending_round, resolved_calls, tuple(resolution_events)
        redactor = _redactor_for_tool_calls(
            self._secret_redactor,
            registered_agent=registered_agent,
            tool_calls=resolved_calls,
        )
        payload = pending_round.model_dump(mode="json")
        payload["tool_calls"] = [
            record.model_dump(mode="json")
            for record in approval_support.pending_tool_call_approvals(
                tool_calls=resolved_calls,
                policy_outcomes=None,
                default_policy_evidence=ToolPolicyEvidence.UNPLANNED,
                redactor=redactor,
            )
        ]
        resolved_round = pending_rounds.PendingToolRound.model_validate(payload)
        source_payload = pending_round.model_dump(mode="json")
        resolved_payload = _require_secret_free_durable_object(
            resolved_round.model_dump(mode="json"),
            redactor=redactor,
            field_name="pending_tool_round",
            schema_root=pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,
        )

        def publish_resolution(
            current_session: Session,
            current_checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if current_session.run_epoch != session.run_epoch:
                raise RuntimeError("Targeted-tool resolution lost its run fence.")
            current = (
                {}
                if current_checkpoint is None
                else copy_durable_json_object(current_checkpoint, "checkpoint")
            )
            if current.get(pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY) != source_payload:
                raise RuntimeError("Pending tool round changed before targeted-tool resolution.")
            current[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY] = resolved_payload
            return copy_durable_json_object(current, "checkpoint")

        await self._session_store.transform_checkpoint(session.id, publish_resolution)
        return resolved_round, resolved_calls, tuple(resolution_events)

    async def rejoin_targeted_call(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        tool_call: runtime_records.ToolCallRequest,
        task_id: str | None,
        invocation_context: InvocationContext | None = None,
    ) -> tuple[Event, ...]:
        """Rejoin a previously bound targeted use before paused execution resumes."""

        if invocation_context is not None and (
            invocation_context.binding.session_id != session.id
            or invocation_context.registered_agent is not registered_agent
            or invocation_context.registered_environment is not registered_environment
        ):
            raise RuntimeError("Targeted-tool rejoin lost frozen invocation authority.")

        invocation = tool_call.targeted_tool_invocation
        if invocation is None:
            return ()
        if (
            invocation.session_id != session.id
            or invocation.effective_tool_name != tool_call.name
            or invocation.model_tool_name != tool_call.model_tool_name
            or invocation.outer_tool_call_id != tool_call.id
            or targeted_arguments_sha256(tool_call.arguments) != invocation.arguments_sha256
        ):
            raise RuntimeError("Paused targeted invocation conflicts with its binding.")
        if not _tool_dispatch_authority_is_current(
            registered_agent,
            invocation.effective_tool_name,
        ):
            raise RuntimeError("Paused targeted invocation lost live dispatch authority.")
        tool_ref = invocation.tool_ref
        if registered_agent.tool_discovery_mode is not None:
            ceiling = tool_capability_ceiling_from_session_metadata(session.metadata)
            discovery_view = current_tool_discovery_view(
                await self._session_store.load_session_operation(
                    session.id,
                    TOOL_DISCOVERY_VIEW_OPERATION_KEY,
                ),
                session_id=session.id,
                generation_id=tool_discovery_generation_id(
                    session_id=session.id,
                    root_invocation_id=session.invocation.root_invocation_id,
                ),
                agent_name=registered_agent.spec.name,
                catalogue=registered_agent.tool_catalogue,
                ceiling=ceiling,
            )
            discovery_record = (
                discovery_view.record_for_reference(tool_ref)
                if tool_ref is not None
                else next(
                    (
                        record
                        for record in discovery_view.grants
                        if record.grant_id == invocation.grant_id
                    ),
                    None,
                )
            )
            if discovery_record is not None:
                try:
                    descriptor = registered_agent.tool_catalogue.descriptor_for_id(
                        discovery_record.tool_id
                    )
                except KeyError:
                    descriptor = None
                if (
                    discovery_record.grant_id != invocation.grant_id
                    or discovery_record.tool_id != invocation.tool_id
                    or discovery_record.tool_name != invocation.effective_tool_name
                    or discovery_record.catalogue_revision != invocation.catalogue_revision
                    or discovery_record.descriptor_version != invocation.descriptor_version
                    or discovery_record.schema_fingerprint != invocation.schema_fingerprint
                    or descriptor is None
                    or not tool_discovery_record_matches_descriptor(
                        discovery_record,
                        descriptor,
                    )
                    or descriptor.name not in ceiling.tool_names
                    or (
                        invocation.dispatch_kind == "gateway"
                        and tool_ref != discovery_record.tool_ref
                    )
                    or (
                        invocation.dispatch_kind == "native"
                        and (
                            tool_ref is not None
                            or invocation.model_tool_name != discovery_record.tool_name
                        )
                    )
                ):
                    raise RuntimeError(
                        "Paused discovered-tool invocation conflicts with its durable view."
                    )
                return ()
            if (
                tool_ref is not None and tool_ref.startswith(TOOL_DISCOVERY_REFERENCE_PREFIX)
            ) or registered_agent.targeted_tool_mode is None:
                raise RuntimeError("Paused discovered-tool invocation lost its durable view grant.")
        if tool_ref is None:
            records = await self._session_store.list_targeted_tool_grants(
                session.id,
                interaction_id=invocation.interaction_id,
            )
            matching = [record for record in records if record.grant_id == invocation.grant_id]
            if len(matching) != 1:
                raise RuntimeError("Paused native invocation lost its durable grant.")
            tool_ref = matching[0].tool_ref
        request = self._targeted_tool_use_request(
            session=session,
            registered_agent=registered_agent,
            registered_environment=registered_environment,
            interaction_id=invocation.interaction_id,
            task_id=task_id,
            tool_ref=tool_ref,
            tool_id=invocation.tool_id,
            tool_name=invocation.effective_tool_name,
            descriptor_version=invocation.descriptor_version,
            schema_fingerprint=invocation.schema_fingerprint,
            model_step_id=invocation.model_step_id,
            outer_tool_call_id=invocation.outer_tool_call_id,
            arguments_digest=invocation.arguments_sha256,
            invocation_id=invocation.invocation_id,
        )
        result = await self._session_store.bind_targeted_tool_grant_use(
            request,
            observed_at=self._clock(),
        )
        if (
            result.disposition is not TargetedToolUseDisposition.REJOINED
            or result.binding is None
            or result.binding.use_id != invocation.use_id
            or result.event is None
        ):
            raise RuntimeError("Paused targeted invocation did not rejoin its binding.")
        delivered = await self._event_writer.fan_out_persisted([result.event])
        return tuple(delivered)

    @timed_phase("authorization")
    async def authorize(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        tool_call: runtime_records.ToolCallRequest,
        request_metadata: dict[str, Any],
        taint_labels: Iterable[str] | None = None,
        tool_round_id: str | None = None,
        recorded_scope: PendingToolApproval | PendingUserInput | None = None,
        dry_run: bool = False,
        reauthorization: bool = False,
        approved_arguments: bool = False,
        inner_tool: runtime_records.RegisteredTool | None = None,
        place: ToolPlace | None = None,
        with_plan: bool = True,
        may_hold: bool = False,
    ) -> ToolPolicyResult:
        """Authorize one call, and with it the runs its tool plans (``Tool.planned_runs``).

        The arguments are ``_authorize_one``'s. A planned run is asked about like the run
        itself, marked as a dry run: a policy that counts calls counts the run when it is made.
        ``with_plan=False`` asks about the call alone. A run the policy would hold holds the call.
        """

        # A proposal's session asks its person there, for the call and for its runs.
        may_hold = may_hold and (
            inner_tool is not None or session_tool_call_proposal(session.metadata) is None
        )

        async def one(
            call: runtime_records.ToolCallRequest,
            labels: Iterable[str] | None,
            inner: runtime_records.RegisteredTool | None,
            at: ToolPlace | str | None,
            dry: bool,
        ) -> ToolPolicyResult:
            return await self._authorize_one(
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                tool_call=call,
                request_metadata=request_metadata,
                taint_labels=labels,
                tool_round_id=tool_round_id,
                recorded_scope=recorded_scope,
                dry_run=dry,
                reauthorization=reauthorization,
                approved_arguments=approved_arguments,
                inner_tool=inner,
                place=at,
                may_hold=may_hold,
            )

        decided = await one(tool_call, taint_labels, inner_tool, place, dry_run)
        tool = registered_agent.executable_tool(tool_call.name) if inner_tool is None else None
        if (
            not with_plan
            or tool is None
            or not plans_runs(tool)
            or decided.decision is ToolPolicyDecision.DENY
        ):
            return decided
        return await decide_with_plan(
            decided,
            tool=tool,
            tool_call=tool_call,
            proposal_only=registered_agent.proposal_tool_names,
            taint_labels=taint_labels or (),
            labels_from=lambda name: _taint_labels_for_source_tool(
                registered_agent, name, policy_result=None
            ),
            ask=lambda inner, call, at, labels: one(call, labels, inner, at, True),
            redactor=self._secret_redactor,
            time_limit=self._tool_timeout_seconds,
        )

    async def plan_still_approved(
        self,
        registered_agent: runtime_records.RegisteredAgentState,
        tool_call: runtime_records.ToolCallRequest,
    ) -> bool:
        """Whether the call's tool still plans the runs stored with the call."""

        return (
            await approved_plan_refusal(
                registered_agent.executable_tool(tool_call.name),
                tool_call,
                time_limit=self._tool_timeout_seconds,
            )
            is None
        )

    async def _authorize_one(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        tool_call: runtime_records.ToolCallRequest,
        request_metadata: dict[str, Any],
        taint_labels: Iterable[str] | None,
        tool_round_id: str | None,
        recorded_scope: PendingToolApproval | PendingUserInput | None,
        dry_run: bool,
        reauthorization: bool,
        approved_arguments: bool,
        inner_tool: runtime_records.RegisteredTool | None,
        place: ToolPlace | str | None,
        may_hold: bool,
    ) -> ToolPolicyResult:
        """Authorize one call; ``recorded_scope`` replays a pause's own environment scope.

        A paused call's live environment may be an unallocated placeholder, so
        re-authorizing it uses the environment and workspace its pause recorded.
        Only ``dry_run`` sets the policy's dry-run marker, only ``reauthorization``
        its re-check marker, and only ``approved_arguments`` (a re-check of
        arguments a person approved) both re-check markers; request metadata can't.
        ``inner_tool`` is a tool another tool runs in ``place``, not the one the agent
        registered under that name. Of a planned run's place only the name exists yet.
        Only a caller that says ``may_hold`` gets ``HOLD`` back. For any other, a call the
        policy would hold requires an approval, and so does one that a proposal's session makes.
        """

        registered_tool = (
            registered_agent.executable_tool(tool_call.name) if inner_tool is None else inner_tool
        )
        error = _registered_tool_argument_error(
            registered_tool,
            tool_call.arguments,
            arguments_state=tool_call.arguments_state,
        )
        if error is not None:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason=error,
                metadata={"reason": "invalid_arguments"},
            )
        policy_metadata = {
            key: value
            for key, value in request_metadata.items()
            if key not in _RUNTIME_POLICY_REQUEST_MARKERS
        }
        if dry_run:
            policy_metadata[TOOL_POLICY_DRY_RUN_METADATA_KEY] = True
        if reauthorization or approved_arguments:
            policy_metadata[TOOL_POLICY_REAUTHORIZATION_METADATA_KEY] = True
        if approved_arguments:
            policy_metadata[APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY] = True
        if taint_labels:
            policy_metadata = metadata_with_taint_labels(policy_metadata, taint_labels)
        request = ToolPolicyRequest(
            session=session.model_copy(deep=True),
            # A fork-controller body is governed as its host agent.
            agent=_copy_agent_spec(registered_agent.spec).model_copy(
                update={"name": registered_agent.policy_agent_name}
            ),
            tool_name=tool_call.name,
            tool_call_id=tool_call.id,
            tool_round_id=tool_round_id,
            tool_effect=(
                ToolEffect.EXTERNAL if registered_tool is None else registered_tool.effect
            ),
            arguments=tool_call.arguments,
            environment_name=(
                _environment_name(registered_environment)
                if recorded_scope is None
                else recorded_scope.environment_name
            ),
            workspace_id=(
                _workspace_id(registered_environment)
                if recorded_scope is None
                else recorded_scope.workspace_id
            ),
            workspace_id_explicit=(
                _workspace_id_explicit(registered_environment)
                if not isinstance(recorded_scope, PendingToolApproval)
                else recorded_scope.workspace_id_explicit
            ),
            metadata=policy_metadata,
        )
        if place is not None:
            workspace = None if isinstance(place, str) else place.workspace
            request.place = place if isinstance(place, str) else place.name
            request.workspace_id = getattr(workspace, "id", None)
            request.workspace_id_explicit = (
                getattr(workspace, "workspace_id_explicit", False) is True
            )
        argument_sets = (
            (request.arguments,)
            if registered_tool is None
            else registered_tool.tool._policy_argument_sets(request.arguments)
        )
        if not argument_sets or len(argument_sets) > 64:
            raise ValueError("Tool policy argument sets must contain between 1 and 64 entries.")
        if len(argument_sets) > 1 or argument_sets[0] is not request.arguments:
            # Policies that authorize the whole call (a preauthorization) need it too.
            request.call_arguments = copy_durable_json_value(request.arguments, "call arguments")
        may_wait = inner_tool is None and not approved_arguments
        if len(argument_sets) == 1:
            if argument_sets[0] is not request.arguments:
                request.arguments = copy_durable_json_value(argument_sets[0], "policy arguments")
            decided = _policys_own(await registered_agent.tool_policy.authorize(request))
            if not may_hold:
                decided = _ask_instead_of_holding(decided)
            return _ask_when_held(session, decided) if may_wait else decided
        selected: ToolPolicyResult | None = None
        metadata: dict[str, Any] = {}
        windows: list[float] = []
        replay_after_worker_loss: list[bool] = []
        for arguments in argument_sets:
            projected = request.model_copy(deep=True)
            projected.arguments = copy_durable_json_value(arguments, "policy arguments")
            result = _policys_own(await registered_agent.tool_policy.authorize(projected))
            if result.decision is ToolPolicyDecision.DENY:
                return result
            # One batch has one approval/evidence record. Distinct gates or
            # conflicting policy evidence must be authorized as separate calls.
            if any(
                key in metadata and metadata[key] != value for key, value in result.metadata.items()
            ):
                return ToolPolicyResult(
                    decision=ToolPolicyDecision.DENY,
                    reason="Batch targets require different policy evidence; call them separately.",
                )
            metadata.update(result.metadata)
            # One person answers for every part, so the shortest window of any is the call's,
            # whichever decision is taken for it; replay after worker loss holds only if every
            # approval-requiring part opted in.
            if result.decision is not ToolPolicyDecision.ALLOW:
                if result.approval_expires_in_seconds is not None:
                    windows.append(result.approval_expires_in_seconds)
                replay_after_worker_loss.append(result.replay_after_worker_loss)
            if selected is None or decision_strength(result) > decision_strength(selected):
                selected = result
        assert selected is not None
        selected = selected.model_copy(
            update={
                "metadata": metadata,
                "approval_expires_in_seconds": min(windows, default=None),
                **(
                    {"replay_after_worker_loss": all(replay_after_worker_loss)}
                    if selected.decision is ToolPolicyDecision.REQUIRE_APPROVAL
                    and replay_after_worker_loss
                    else {}
                ),
            }
        )
        if not may_hold:
            selected = _ask_instead_of_holding(selected)
        return _ask_when_held(session, selected) if may_wait else selected

    async def refuse_after_stop(
        self, session: Session, decided: ToolPolicyResult
    ) -> ToolPolicyResult:
        """Deny a call that is about to wait when the conversation that held it was stopped."""

        if decided.decision is not ToolPolicyDecision.REQUIRE_APPROVAL or await still_asked_for(
            self._session_store, session
        ):
            return decided
        return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason=_STOPPED_BEFORE_ASKED)

    async def prior_taint_labels(
        self,
        *,
        session_id: str,
        registered_agent: runtime_records.RegisteredAgentState,
        request_metadata: dict[str, Any],
    ) -> set[str]:
        labels: set[str] = set(taint_labels_from_metadata(request_metadata))
        session = await self._session_store.load(session_id)
        if session is not None:
            labels.update(taint_labels_from_metadata(session.metadata))
            if (held := session_held_tool_call(session)) is not None:
                labels.update(held.taint_labels)
        taint_policy = _taint_policy(registered_agent.tool_policy)
        if taint_policy is None:
            return labels
        for event_type in TAINT_SOURCE_EVENT_TYPES:
            records = await query_all_event_records(
                self._session_store,
                EventQuery(
                    session_id=session_id,
                    event_type=event_type,
                    limit=5000,
                ),
            )
            for record in records:
                if record.event.tool_name is not None and brings_taint(record.event):
                    for name in registered_agent.taint_source_names(record.event.tool_name):
                        labels.update(taint_policy.labels_for_source_tool(name))
        return labels

    @timed_phase("round_commit", shared=True)
    async def pause_for_approval(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        tool_call: runtime_records.ToolCallRequest,
        tool_calls: list[runtime_records.ToolCallRequest],
        policy_outcomes: list[runtime_records.ToolCallPolicyOutcome] | None,
        active_taint_by_id: Mapping[str, frozenset[str]],
        task_id: str | None,
        policy_result: ToolPolicyResult,
        structured_output: StructuredOutputSpec | None,
        thinking: ThinkingConfig | None,
        max_steps: int | None,
        limits: RunLimits | None,
        budget_limits: tuple[BudgetLimit, ...] | None,
        retry_policy: RetryPolicy | None,
        tool_round_identity: ToolRoundIdentity,
        deferred_messages: list[Message] | None = None,
        recovered: bool = False,
    ) -> tuple[PendingToolApproval, list[Event]]:
        tool_round_identity = copy_tool_round_identity(tool_round_identity)
        redactor = _redactor_for_tool_calls(
            self._secret_redactor,
            registered_agent=registered_agent,
            tool_calls=tool_calls,
        )
        checkpoint = await self._session_store.load_checkpoint(session.id)
        checkpoint = {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if pending_round is None:
            raise RuntimeError("Session has no pending tool round for its approval.")
        _require_matching_policy_round(
            pending_round=pending_round,
            tool_round_identity=tool_round_identity,
            tool_calls=tool_calls,
        )
        if (
            pending_approval_reader.pending_approval_from_checkpoint(
                checkpoint,
                redactor=self._secret_redactor,
                consume_on_rejection=True,
            )
            is not None
        ):
            raise RuntimeError("Session already has a pending tool approval.")

        round_ttls = [policy_result.approval_expires_in_seconds]
        replay_after_worker_loss = (
            policy_result.decision is ToolPolicyDecision.REQUIRE_APPROVAL
            and policy_result.replay_after_worker_loss
        )
        if policy_outcomes is not None:
            round_ttls.extend(
                outcome.result.approval_expires_in_seconds
                for outcome in policy_outcomes
                if outcome.result is not None
                and outcome.result.decision == ToolPolicyDecision.REQUIRE_APPROVAL
            )
            replay_after_worker_loss = replay_after_worker_loss and all(
                outcome.result.replay_after_worker_loss
                for outcome in policy_outcomes
                if outcome.result is not None
                and outcome.result.decision == ToolPolicyDecision.REQUIRE_APPROVAL
            )
        bounded_ttls = [ttl for ttl in round_ttls if ttl is not None]
        requested_at = self._clock()
        expires_at: datetime | None = None
        if bounded_ttls:
            expires_at = requested_at + timedelta(seconds=min(bounded_ttls))
        pending_calls = approval_support.pending_tool_call_approvals(
            tool_calls=tool_calls,
            policy_outcomes=policy_outcomes,
            active_taint_by_id=active_taint_by_id,
            redactor=redactor,
        )
        approval = PendingToolApproval(
            approval_id=str(uuid4()),
            **tool_round_identity.payload(),
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            arguments=copy_json_value(tool_call.arguments, "arguments"),
            agent_name=registered_agent.spec.name,
            environment_name=_environment_name(registered_environment),
            workspace_id=_workspace_id(registered_environment),
            workspace_id_explicit=_workspace_id_explicit(registered_environment),
            task_id=task_id,
            execution_profile_fingerprint=pending_round.execution_profile_fingerprint,
            publish_arguments=_tool_round_publishes_arguments(registered_agent, pending_calls),
            secret_resolution_scope=(
                pending_approval_reader.tool_round_secret_resolution_scope(pending_round)
            ),
            reason=(
                None if policy_result.reason is None else redactor.redact_text(policy_result.reason)
            ),
            metadata=copy_durable_metadata(
                redactor.redact_json_values(policy_result.metadata),
            ),
            tool_calls=pending_calls,
            structured_output=copy_structured_output_spec(structured_output),
            thinking=thinking,
            max_steps=max_steps,
            max_steps_unbounded=True if max_steps is None else None,
            limits=copy_run_limits(limits) if limits is not None else None,
            run_limit_accounting=pause_run_limit_accounting_context(
                pending_round.run_limit_accounting, now=self._clock()
            ),
            budget_limits=(
                copy_request_budget_limits(budget_limits) if budget_limits is not None else None
            ),
            retry_policy=copy_retry_policy(retry_policy) if retry_policy is not None else None,
            expires_at=expires_at,
            replay_after_worker_loss=replay_after_worker_loss,
            approval_context=await approval_context(
                session_store=self._session_store,
                session_id=session.id,
                tool_name=tool_call.name,
                tool_effect=_tool_effect(registered_agent, tool_call),
                policy_result=policy_result,
                taint_policy=_taint_policy(registered_agent.tool_policy),
                active_taint_labels=active_taint_by_id.get(tool_call.id, frozenset()),
                same_round_sources=_same_round_taint_sources(tool_call, policy_outcomes),
                source_names=registered_agent.taint_source_names,
            ),
        )
        approval_payload = _require_secret_free_durable_object(
            approval.model_dump(mode="json"),
            redactor=redactor,
            field_name="pending_tool_approval",
            schema_root=pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
        )
        planned_round = _planned_pending_tool_round(
            pending_round=pending_round,
            tool_calls=tool_calls,
            policy_outcomes=policy_outcomes,
            active_taint_by_id=active_taint_by_id,
            redactor=redactor,
            deferred_messages=deferred_messages,
        )
        planned_round_payload = _require_secret_free_durable_object(
            planned_round.model_dump(mode="json"),
            redactor=redactor,
            field_name="pending_tool_round",
            schema_root=pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,
        )
        # Retain the exact serialized source for the compare-and-swap. Parsing
        # an older checkpoint fills model defaults (including policy version
        # fields), which is useful for behavior but must not change the value
        # we require the atomic publication to replace.
        source_round_payload = copy_json_value(
            checkpoint[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY],
            "pending_tool_round",
        )
        # Recovery can own a fenced session in a non-running status (for
        # example an incomplete-session claim over INTERRUPTED). Bind the
        # publication to the exact claimed status and epoch rather than
        # broadening recovery to a fixed set of statuses.
        eligible_statuses = {session.status} if recovered else {SessionStatus.RUNNING}
        # What the call rests on, frozen in the same write that makes it wait. Only a
        # session that can reach kept knowledge has one to read.
        reliance_payload = (
            None
            if _knowledge_store(registered_environment) is None
            else (
                await knowledge_reliance(
                    self._session_store,
                    session=session,
                    approval_id=approval.approval_id,
                    tool_call_id=approval.tool_call_id,
                )
            ).model_dump(mode="json")
        )

        def publish_policy_and_approval(
            current_session: Session,
            current_checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if (
                current_session.status not in eligible_statuses
                or current_session.run_epoch != session.run_epoch
            ):
                raise RuntimeError("Tool approval publication lost its run fence.")
            current = (
                {}
                if current_checkpoint is None
                else copy_durable_record(current_checkpoint, "checkpoint")
            )
            if session_held_tool_call(session) is not None:
                if withdrawn(current):
                    raise RuntimeError(_STOPPED_BEFORE_ASKED)
                # The store compares each key that this changes: a stop that withdraws the
                # proposal from here on makes the publication fail.
                current[ASKED_CHECKPOINT_KEY] = True
            if (
                current.get(pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY)
                != source_round_payload
            ):
                raise RuntimeError("Pending tool round changed before approval publication.")
            if pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY in current:
                raise RuntimeError("Session already has a pending tool approval.")
            if pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY in current:
                raise RuntimeError("Session has an orphaned approval resolution intent.")
            current[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY] = planned_round_payload
            current[pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY] = approval_payload
            if reliance_payload is None:
                # A record left from an earlier approval is not this call's.
                current.pop(KNOWLEDGE_RELIANCE_CHECKPOINT_KEY, None)
            else:
                current[KNOWLEDGE_RELIANCE_CHECKPOINT_KEY] = reliance_payload
            if recovered and _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY in current:
                interrupt_payload = current[_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY]
                if type(interrupt_payload) is not dict:
                    raise RuntimeError(
                        "Recovered approval has an invalid pending interruption payload."
                    )
                interrupt_payload = copy_json_value(
                    interrupt_payload,
                    "pending_session_interrupt",
                )
                interrupt_payload.update(
                    {
                        "interruption_type": (_INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED),
                        **tool_round_identity.payload(),
                        "approval_id": approval.approval_id,
                        "tool_call_id": approval.tool_call_id,
                        **approval_support.bounded_pending_approval_event_payload(
                            approval,
                            redactor=redactor,
                        ),
                        "recovered": True,
                    }
                )
                current[_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY] = interrupt_payload
            # Existing checkpoint roots were validated by their owning
            # publication boundary. Re-scanning the whole checkpoint with this
            # invocation's secrets would misclassify unrelated protocol values
            # (for example a finish reason containing "tool") as leaked data.
            return copy_durable_json_object(current, "checkpoint")

        checkpoint_event = _redact_event_for_invocation(
            _event_with_tool_round_authority(
                Event(
                    type=EventType.SESSION_CHECKPOINTED,
                    session_id=session.id,
                    agent_name=registered_agent.spec.name,
                    environment_name=_environment_name(registered_environment),
                    payload={
                        "checkpoint": pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
                        "approval_id": approval.approval_id,
                        "tool_call_id": approval.tool_call_id,
                        **tool_round_identity.payload(),
                    },
                ),
                tool_round_identity,
                "approval_id",
            ),
            redactor=redactor,
        )
        requested_payload = {
            **_published_argument_presence(
                tool_call, registered_agent.executable_tool(tool_call.name)
            ),
            **tool_round_identity.payload(),
            "approval_id": approval.approval_id,
            "tool_call_id": approval.tool_call_id,
            **approval_support.bounded_pending_approval_event_payload(
                approval,
                redactor=redactor,
            ),
        }
        if recovered:
            requested_payload["recovered"] = True
        requested_event = _redact_event_for_invocation(
            approval_support.event_with_pending_approval_authority(
                _event_with_tool_round_authority(
                    Event(
                        type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
                        timestamp=requested_at,
                        session_id=session.id,
                        agent_name=registered_agent.spec.name,
                        environment_name=_environment_name(registered_environment),
                        tool_name=approval.tool_name,
                        payload=requested_payload,
                    ),
                    tool_round_identity,
                    "approval_id",
                ),
                approval,
            ),
            redactor=redactor,
        )
        events = [checkpoint_event, requested_event]
        target_checkpoint = publish_policy_and_approval(session, checkpoint)
        transcript_cursor = await self._session_store.load_transcript_cursor(session.id)
        prepared = approval_publication.prepare_approval_publication(
            session_id=session.id,
            publication_id=f"approval-open:{approval.approval_id}",
            kind="approval-open",
            intent={
                "schema_version": 1,
                "approval_id": approval.approval_id,
                "tool_call_id": approval.tool_call_id,
                **tool_round_identity.payload(),
                "tool_call_ids": [call.tool_call_id for call in planned_round.tool_calls],
                "source_round_digest": runtime_publication_checkpoint_value_digest(
                    source_round_payload
                ),
                "planned_round_digest": runtime_publication_checkpoint_value_digest(
                    planned_round_payload
                ),
                "approval_digest": runtime_publication_checkpoint_value_digest(approval_payload),
                "event_ids": [event.id for event in events],
            },
            source_checkpoint=checkpoint,
            target_checkpoint=target_checkpoint,
            events=events,
            expected_statuses=eligible_statuses,
            expected_run_epoch=session.run_epoch,
            expected_transcript_cursor=transcript_cursor,
        )
        events = list(prepared.request.events)
        cancellation = await approval_publication.publish_approval_with_exact_replay(
            prepared,
            session_store=self._session_store,
            event_writer=self._event_writer,
        )
        if cancellation is not None:
            raise cancellation
        return approval, events

    @timed_phase("admission")
    async def checkpoint_tool_round_policy_plan(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        tool_calls: list[runtime_records.ToolCallRequest],
        policy_outcomes: list[runtime_records.ToolCallPolicyOutcome],
        active_taint_by_id: Mapping[str, frozenset[str]],
        tool_round_identity: ToolRoundIdentity,
        recovered: bool = False,
    ) -> pending_rounds.PendingToolRound:
        """Atomically replace an unplanned round with its durable policy plan."""

        tool_round_identity = copy_tool_round_identity(tool_round_identity)
        redactor = _redactor_for_tool_calls(
            self._secret_redactor,
            registered_agent=registered_agent,
            tool_calls=tool_calls,
        )
        checkpoint = await self._session_store.load_checkpoint(session.id)
        checkpoint = {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if pending_round is None:
            raise RuntimeError("Session has no pending tool round for its policy plan.")
        _require_matching_policy_round(
            pending_round=pending_round,
            tool_round_identity=tool_round_identity,
            tool_calls=tool_calls,
        )
        if (
            pending_approval_reader.pending_approval_from_checkpoint(
                checkpoint,
                redactor=self._secret_redactor,
                consume_on_rejection=True,
            )
            is not None
        ):
            raise RuntimeError("Session already has a pending tool approval.")
        planned_round = _planned_pending_tool_round(
            pending_round=pending_round,
            tool_calls=tool_calls,
            policy_outcomes=policy_outcomes,
            active_taint_by_id=active_taint_by_id,
            redactor=redactor,
        )
        # Retain the exact durable source for the compare-and-swap. Additive
        # model defaults, including assistant publication evidence introduced
        # after an older v2 stage was written, must not fabricate a mismatch.
        source_round_payload = copy_json_value(
            checkpoint[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY],
            "pending_tool_round",
        )
        eligible_statuses = {session.status} if recovered else {SessionStatus.RUNNING}
        planned_round_payload = _require_secret_free_durable_object(
            planned_round.model_dump(mode="json"),
            redactor=redactor,
            field_name="pending_tool_round",
            schema_root=pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,
        )

        def publish_policy_plan(
            current_session: Session,
            current_checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if (
                current_session.status not in eligible_statuses
                or current_session.run_epoch != session.run_epoch
            ):
                raise RuntimeError("Tool policy publication lost its run fence.")
            current = (
                {}
                if current_checkpoint is None
                else copy_durable_record(current_checkpoint, "checkpoint")
            )
            if (
                current.get(pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY)
                != source_round_payload
            ):
                raise RuntimeError("Pending tool round changed before policy publication.")
            if pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY in current:
                raise RuntimeError("Session already has a pending tool approval.")
            if pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY in current:
                raise RuntimeError("Session has an orphaned approval resolution intent.")
            current[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY] = planned_round_payload
            return copy_durable_json_object(current, "checkpoint")

        await self._session_store.transform_checkpoint(session.id, publish_policy_plan)
        return planned_round

    async def fail_closed_recovery_policy_plan(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        tool_calls: list[runtime_records.ToolCallRequest],
        request_metadata: dict[str, Any],
        durable_tool_calls: list[PendingToolCallApproval] | None = None,
        tool_exposure: ResolvedToolExposureAuthority | None = None,
    ) -> runtime_records.ToolRoundPolicyPlan:
        """Build a manual gate without replaying an outcome-ambiguous policy.

        A process can stop after ``authorize()`` returns but before its result is
        durably published. Re-running a stateful or time-sensitive policy cannot
        prove what that earlier invocation decided. Ambiguous registered calls
        therefore carry explicit non-authoritative evidence and no policy
        decision. The round still pauses for operator acknowledgement, but that
        acknowledgement can only close the ambiguous calls as blocked; it can
        never authorize dispatch. Recognized durable legacy outcomes remain
        authoritative.
        """

        if durable_tool_calls is not None:
            if [
                (call.tool_call_id, call.tool_name, call.arguments, call.arguments_state)
                for call in durable_tool_calls
            ] != [
                (call.id, call.name, call.arguments, call.arguments_state) for call in tool_calls
            ]:
                raise RuntimeError(
                    "Durable recovery policy calls do not match the pending tool round."
                )
            durable_by_id = {call.tool_call_id: call for call in durable_tool_calls}
        else:
            durable_by_id = {}
        durable_taint_labels = stored_taint_labels(registered_agent, durable_by_id.values())
        recognized_decisions = {decision.value for decision in ToolPolicyDecision}
        policy_outcomes: list[runtime_records.ToolCallPolicyOutcome] = []
        authoritative_approval_tool_call: runtime_records.ToolCallRequest | None = None
        ambiguous_tool_call: runtime_records.ToolCallRequest | None = None
        executable_names = registered_agent.executable_tool_names
        exposed_names = (
            executable_names
            if tool_exposure is None
            else frozenset((*tool_exposure.tool_names, *registered_agent.runtime_tools))
        )
        has_authorizable_call = any(
            call.name in executable_names
            and (call.name in exposed_names or call.targeted_tool_invocation is not None)
            and _tool_dispatch_authority_is_current(registered_agent, call.name)
            for call in tool_calls
        )
        taint_labels = (
            await self.prior_taint_labels(
                session_id=session.id,
                registered_agent=registered_agent,
                request_metadata=request_metadata,
            )
            if has_authorizable_call
            else set()
        )
        active_taint_labels: dict[str, frozenset[str]] = {}
        for tool_call in tool_calls:
            active_taint_labels[tool_call.id] = frozenset(taint_labels)
            if tool_call.name not in executable_names or not _tool_dispatch_authority_is_current(
                registered_agent,
                tool_call.name,
            ):
                policy_outcomes.append(
                    runtime_records.ToolCallPolicyOutcome(
                        call=tool_call,
                        result=None,
                        evidence=ToolPolicyEvidence.UNREGISTERED,
                    )
                )
                continue
            if tool_call.name not in exposed_names and tool_call.targeted_tool_invocation is None:
                policy_outcomes.append(
                    runtime_records.ToolCallPolicyOutcome(
                        call=tool_call,
                        result=None,
                        evidence=ToolPolicyEvidence.UNEXPOSED,
                    )
                )
                continue
            durable_call = durable_by_id.get(tool_call.id)
            policy_result: ToolPolicyResult | None
            policy_evidence: ToolPolicyEvidence
            # A simulated call is planned as any other: its durable decision, or
            # none, which a fork refuses below like every orphaned call.
            if durable_call is not None and durable_call.policy_decision in recognized_decisions:
                restored = approval_support.policy_result_from_pending_tool_call(durable_call)
                if restored is None:
                    raise AssertionError("Recognized durable policy decision was not restored.")
                policy_result = restored
                policy_evidence = ToolPolicyEvidence.AUTHORITATIVE
                active_taint_labels[tool_call.id] = durable_taint_labels[tool_call.id]
            elif tool_call.arguments_state == "unavailable":
                # Calls whose wire arguments could not be decoded are always
                # refused before any policy runs, so recovery never has an
                # ambiguous policy outcome for them.
                policy_result = unavailable_arguments_policy_result()
                policy_evidence = ToolPolicyEvidence.AUTHORITATIVE
            else:
                policy_result = None
                policy_evidence = ToolPolicyEvidence.AMBIGUOUS
            policy_outcomes.append(
                runtime_records.ToolCallPolicyOutcome(
                    call=tool_call,
                    result=policy_result,
                    evidence=policy_evidence,
                )
            )
            if (
                authoritative_approval_tool_call is None
                and policy_result is not None
                and policy_result.decision == ToolPolicyDecision.REQUIRE_APPROVAL
            ):
                authoritative_approval_tool_call = tool_call
            if ambiguous_tool_call is None and policy_evidence is ToolPolicyEvidence.AMBIGUOUS:
                ambiguous_tool_call = tool_call
            if policy_result is not None:
                taint_labels.update(
                    _taint_labels_for_source_tool(
                        registered_agent,
                        tool_call.name,
                        policy_result=policy_result,
                    )
                )

        if carries_fork_overlay(session.metadata):
            # No one may decide a gate in a controller's fork, so a call the
            # stopped round left without a decision, or that would wait on an
            # approval, is refused instead: it was never run, and the fork
            # continues with a clean next step.
            policy_outcomes = [
                outcome
                if outcome.evidence is not ToolPolicyEvidence.AMBIGUOUS
                and (
                    outcome.result is None
                    or outcome.result.decision is not ToolPolicyDecision.REQUIRE_APPROVAL
                )
                else runtime_records.ToolCallPolicyOutcome(
                    call=outcome.call,
                    result=fork_allowance_refusal(
                        FORK_ORPHANED_CALL_REFUSAL,
                        prior_decision=(
                            "ambiguous"
                            if outcome.evidence is ToolPolicyEvidence.AMBIGUOUS
                            else "require_approval"
                        ),
                    ),
                    evidence=ToolPolicyEvidence.AUTHORITATIVE,
                )
                for outcome in policy_outcomes
            ]
            return runtime_records.ToolRoundPolicyPlan(
                outcomes=policy_outcomes,
                pending_approval=None,
                active_taint_labels=active_taint_labels,
            )
        if (
            authoritative_approval_tool_call or ambiguous_tool_call
        ) is not None and not await still_asked_for(self._session_store, session):
            # A held call has its session to itself, so the refusal is about that one call.
            refusal = ToolPolicyResult(
                decision=ToolPolicyDecision.DENY, reason=_STOPPED_BEFORE_ASKED
            )
            return runtime_records.ToolRoundPolicyPlan(
                outcomes=[
                    runtime_records.ToolCallPolicyOutcome(
                        call=outcome.call,
                        result=refusal,
                        evidence=ToolPolicyEvidence.AUTHORITATIVE,
                    )
                    for outcome in policy_outcomes
                ],
                pending_approval=None,
                active_taint_labels=active_taint_labels,
            )
        # A durable REQUIRE_APPROVAL decision must own the visible gate even
        # when an earlier sibling is ambiguous. Otherwise a "continue safely"
        # acknowledgement for the ambiguous call could also execute the
        # authoritatively approval-gated sibling without presenting that
        # approval as the operator's decision.
        approval_tool_call = authoritative_approval_tool_call or ambiguous_tool_call
        if approval_tool_call is None:
            return runtime_records.ToolRoundPolicyPlan(
                outcomes=policy_outcomes,
                pending_approval=None,
                active_taint_labels=active_taint_labels,
            )
        approval_outcome = next(
            outcome for outcome in policy_outcomes if outcome.call.id == approval_tool_call.id
        )
        approval_result = approval_outcome.result
        if approval_outcome.evidence is ToolPolicyEvidence.AMBIGUOUS:
            approval_result = ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                reason=_AMBIGUOUS_POLICY_RECOVERY_REASON,
                metadata=_AMBIGUOUS_POLICY_RECOVERY_METADATA,
            )
        if approval_result is None:
            raise AssertionError("Recovery approval lost its display policy result.")
        return runtime_records.ToolRoundPolicyPlan(
            outcomes=policy_outcomes,
            active_taint_labels=active_taint_labels,
            pending_approval=runtime_records.PendingToolApprovalPlan(
                call=approval_tool_call,
                calls=[outcome.call for outcome in policy_outcomes],
                policy_outcomes=policy_outcomes,
                policy_result=approval_result,
            ),
        )


def _registered_mcp_tool_authority_is_unavailable(
    registered_tool: runtime_records.RegisteredTool | None,
) -> bool:
    if registered_tool is None or not isinstance(registered_tool.tool, McpToolAdapter):
        return False
    return not registered_tool.tool._dispatch_authority_is_current()


def _tool_dispatch_authority_is_current(
    registered_agent: runtime_records.RegisteredAgentState,
    tool_name: str,
) -> bool:
    return not _registered_mcp_tool_authority_is_unavailable(
        registered_agent.executable_tool(tool_name)
    )


def _tool_round_publishes_arguments(
    registered_agent: runtime_records.RegisteredAgentState,
    calls: list[PendingToolCallApproval],
) -> bool:
    """Require every paused call, and each run it plans, to permit one shared projection."""

    for call in calls:
        registered_tool = registered_agent.executable_tool(call.tool_name)
        if registered_tool is None or not registered_tool.publish_arguments:
            return False
        inner_tools = {inner.name: inner for inner in registered_tool.runs_tools}
        if not all(inner_tools[run.tool_name].publish_arguments for run in call.planned_runs):
            return False
    return True


def _same_round_taint_sources(
    tool_call: runtime_records.ToolCallRequest,
    policy_outcomes: list[runtime_records.ToolCallPolicyOutcome] | None,
) -> list[str]:
    """The earlier calls in the round whose labels ``tool_call`` was authorized with.

    As in policy planning, a call adds its labels unless policy denied it.
    """

    names: list[str] = []
    for outcome in policy_outcomes or ():
        if outcome.call.id == tool_call.id:
            break
        if outcome.result is not None and outcome.result.decision != ToolPolicyDecision.DENY:
            names.append(outcome.call.name)
    return names


def _taint_labels_for_source_tool(
    registered_agent: runtime_records.RegisteredAgentState,
    tool_name: str,
    *,
    policy_result: ToolPolicyResult | None,
) -> set[str]:
    """The labels a call brings to the calls after it, all of them unless it was denied.

    A call that waits for approval brings them too. One decision settles its whole round,
    and the later calls aren't authorized again before they run.
    """

    taint_policy = _taint_policy(registered_agent.tool_policy)
    if taint_policy is None:
        return set()
    if policy_result is not None and policy_result.decision == ToolPolicyDecision.DENY:
        return set()
    return {
        label
        for name in registered_agent.taint_source_names(tool_name)
        for label in taint_policy.labels_for_source_tool(name)
    }


def stored_taint_labels(
    registered_agent: runtime_records.RegisteredAgentState,
    tool_calls: Iterable[PendingToolCallApproval],
) -> dict[str, frozenset[str]]:
    """The labels each call of a stored round is judged and run with, by call ID.

    They are the recorded ones and those of the round's earlier calls. An older version
    recorded none for a call that waited, and an adopted policy can name other sources.
    """

    if _taint_policy(registered_agent.tool_policy) is None:
        return {call.tool_call_id: frozenset(call.active_taint_labels) for call in tool_calls}
    labels: dict[str, frozenset[str]] = {}
    earlier: set[str] = set()
    for call in tool_calls:
        labels[call.tool_call_id] = frozenset(earlier.union(call.active_taint_labels))
        # A denied call never runs, nor does one without a decision this version knows.
        if not pending_approval_reader.tool_call_plan_refused(call):
            earlier |= _taint_labels_for_source_tool(
                registered_agent, call.tool_name, policy_result=None
            )
    return labels


def policy_denial_payload_fields(
    *,
    tool_name: str,
    denied_by: str,
    decision: str,
    reason: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "tool_name": require_clean_nonblank(tool_name, "tool_name"),
        "denied_by": require_clean_nonblank(denied_by, "denied_by"),
        "decision": require_clean_nonblank(decision, "decision"),
        "reason": require_nonblank(reason, "reason"),
        "metadata": copy_durable_metadata(metadata),
    }
