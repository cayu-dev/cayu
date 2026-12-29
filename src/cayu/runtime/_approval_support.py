from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

from cayu._command_diagnostics import COMMAND_DENIAL_HINTS
from cayu._validation import (
    compact_json_utf8_size,
    copy_durable_json_value,
    copy_durable_metadata,
    copy_durable_record,
    copy_json_value,
)
from cayu.approvals._recorded_decision import ApprovalDecision
from cayu.approvals.actors import expiry_resolution_actor, recovery_resolution_actor
from cayu.approvals.authorization_grants import TOOL_AUTHORIZATION_GRANT_METADATA_KEY
from cayu.approvals.review import HumanReviewCall, HumanReviewPlannedRun
from cayu.approvals.revisions import (
    APPROVAL_REVISION_METADATA_KEY,
    validate_approval_revision_metadata,
)
from cayu.approvals.tools import (
    PendingToolApproval,
    PendingToolCallApproval,
    ResolutionActor,
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
    ToolPolicyEvidence,
    pending_tool_call_for_approval_event,
    resolution_actor_payload,
)
from cayu.approvals.user_input import USER_INPUT_DECISION_REASON_KEY
from cayu.context.structured_output import public_structured_output_payload
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_nested_payload_authority,
    event_with_runtime_payload_authority,
)
from cayu.execution_units import ToolRoundIdentity, copy_tool_round_identity
from cayu.releases import ReleaseIdentity, release_event_fields
from cayu.runtime import _resume_ledger as resume_ledger
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _tool_results as tool_results
from cayu.runtime import _tool_round_recovery as tool_round_recovery
from cayu.runtime._invocation_secrets import SecretResolutionScope
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions._checkpoint_mutations import runtime_publication_checkpoint_value_digest
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.tools import _argument_publication as tool_argument_publication
from cayu.tools.base import ToolResult
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY
from cayu.tools.policy import (
    POLICY_NAME_METADATA_KEY,
    ToolPolicyDecision,
    ToolPolicyResult,
    policy_name_from_metadata,
)
from cayu.vaults.redaction import SecretRedactor

APPROVAL_INTERRUPT_CLOSE_INTENT_KEY = "approval_close_intent"


def approval_interrupt_close_intent(approval: PendingToolApproval) -> dict[str, str]:
    """Bind interruption closure to the exact approval and model/tool round."""
    return {
        "approval_id": approval.approval_id,
        "tool_call_id": approval.tool_call_id,
        "tool_round_id": approval.tool_round_id,
        "model_step_id": approval.model_step_id,
        "model_attempt_id": approval.model_attempt_id,
    }


BUSINESS_APPROVAL_RESOLUTION_METADATA_KEY = "cayu:business_approval"
BUSINESS_APPROVAL_ROUTING_METADATA_KEY = "cayu:business_approval_routing"
# What a business approval's audit reads from its events.
_BUSINESS_APPROVAL_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        BUSINESS_APPROVAL_RESOLUTION_METADATA_KEY: (
            "kind",
            "outcome",
            "condition_text",
            "approver_id",
            "approver_tier",
            "required_tier",
            "chain",
        ),
        BUSINESS_APPROVAL_ROUTING_METADATA_KEY: ("kind", "required_tier", "chain"),
    }
)
_APPROVAL_TERMINAL_EVENT_TYPES = frozenset(
    {
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
    }
)
_USER_INPUT_ROUND_TERMINAL_EVENT_TYPES = frozenset(
    {
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
    }
)
_APPROVAL_HISTORY_EVENT_TYPES = frozenset(
    {
        EventType.SESSION_RESUMED,
        EventType.TOOL_CALL_APPROVED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.TOOL_CALL_APPROVAL_EXPIRED,
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
    }
)

_RUNTIME_APPROVAL_IDENTITY_FIELDS = (
    "approval_id",
    "model_step_id",
    "model_attempt_id",
    "tool_round_id",
)
_EXECUTION_PROFILE_FINGERPRINT_FIELD = "execution_profile_fingerprint"


def event_with_pending_approval_authority(
    event: Event,
    approval: PendingToolApproval,
) -> Event:
    """Attest approval identities from one validated runtime checkpoint model."""

    if type(approval) is not PendingToolApproval:
        raise TypeError("approval must be a PendingToolApproval.")
    top_level_fields = tuple(
        field_name
        for field_name in _RUNTIME_APPROVAL_IDENTITY_FIELDS
        if event.payload.get(field_name) == getattr(approval, field_name)
    )
    if (
        approval.execution_profile_fingerprint is not None
        and event.payload.get(_EXECUTION_PROFILE_FINGERPRINT_FIELD)
        == approval.execution_profile_fingerprint
    ):
        top_level_fields = (*top_level_fields, _EXECUTION_PROFILE_FINGERPRINT_FIELD)
    if top_level_fields:
        event = event_with_runtime_payload_authority(event, *top_level_fields)
    nested = event.payload.get("approval")
    nested_paths = tuple(
        ("approval", field_name)
        for field_name in _RUNTIME_APPROVAL_IDENTITY_FIELDS
        if type(nested) is dict and nested.get(field_name) == getattr(approval, field_name)
    )
    if nested_paths:
        event = event_with_runtime_nested_payload_authority(event, *nested_paths)
    return event


def approval_resolution_intent_for(
    approval: PendingToolApproval,
    *,
    decision: ToolApprovalDecision,
    resolution_request_digest: str | None,
    reviewed_approval_digest: str | None = None,
    pause_resolved_at: datetime | None = None,
    approved_arguments: pending_approval_reader.ApprovedToolArguments | None = None,
) -> pending_approval_reader.ApprovalResolutionIntent:
    if type(approval) is not PendingToolApproval:
        raise TypeError("Pending approval must be a PendingToolApproval.")
    if type(decision) is not ToolApprovalDecision:
        raise TypeError("Approval resolution decision must be a ToolApprovalDecision.")
    return pending_approval_reader.ApprovalResolutionIntent(
        approval_id=approval.approval_id,
        tool_call_id=approval.tool_call_id,
        tool_round_id=approval.tool_round_id,
        model_step_id=approval.model_step_id,
        model_attempt_id=approval.model_attempt_id,
        decision=decision,
        resolution_request_digest=resolution_request_digest,
        reviewed_approval_digest=reviewed_approval_digest,
        pause_resolved_at=pause_resolved_at,
        approved_arguments=approved_arguments,
    )


def approved_arguments_for_call(
    intent: pending_approval_reader.ApprovalResolutionIntent | None,
    tool_call_id: str,
) -> dict[str, Any] | None:
    """Return the arguments a person approved for this call, if they changed it.

    Only the gating call can carry changed arguments; every sibling keeps the
    model's arguments.
    """

    if intent is None or intent.approved_arguments is None or tool_call_id != intent.tool_call_id:
        return None
    return copy_durable_json_value(intent.approved_arguments.arguments, "approved_arguments")


# Two requests that agree in these are equal: the second one is accepted as a retry of the
# first, whatever its other fields say. ``_stored_approval`` has a rule for each of those.
RESOLUTION_DIGEST_FIELDS = frozenset(
    {"review_reference", "decision", "arguments", "reason", "metadata", "resolved_by"}
)


def approval_resolution_request_digest(request: ToolApprovalRequest) -> str:
    """Bind retry-visible audit input without copying it into checkpoint state."""

    if type(request) is not ToolApprovalRequest:
        raise TypeError("request must be a ToolApprovalRequest.")
    return runtime_publication_checkpoint_value_digest(
        request.model_dump(
            mode="json",
            # Absent approved arguments are excluded, so earlier digests hold.
            include=set(RESOLUTION_DIGEST_FIELDS),
        )
    )


def require_resolution_intent_matches_approval(
    intent: pending_approval_reader.ApprovalResolutionIntent,
    *,
    approval: PendingToolApproval,
) -> None:
    expected = approval_resolution_intent_for(
        approval,
        decision=intent.decision,
        resolution_request_digest=intent.resolution_request_digest,
        pause_resolved_at=intent.pause_resolved_at,
        reviewed_approval_digest=(
            None
            if intent.reviewed_approval_digest is None
            else runtime_publication_checkpoint_value_digest(approval.model_dump(mode="json"))
        ),
        approved_arguments=intent.approved_arguments,
    )
    if intent != expected:
        raise RuntimeError("Approval resolution intent conflicts with its pending approval.")


def checkpoint_with_approval_resolution_intent(
    checkpoint: dict[str, Any] | None,
    *,
    approval: PendingToolApproval,
    decision: ToolApprovalDecision,
    resolution_request_digest: str,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
    reviewed_approval_digest: str | None = None,
    pause_resolved_at: datetime | None = None,
    approved_arguments: pending_approval_reader.ApprovedToolArguments | None = None,
    knowledge_coverage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Set or validate one immutable decision inside an approval claim.

    ``knowledge_coverage`` is the record of the doubts the approval covered
    (``cayu.knowledge._approved_call_check``), written with a new decision only: a
    claim that finds the decision already made keeps the record made with it.
    """

    copied = _checkpoint_with_exact_pending_approval_round(
        checkpoint,
        approval=approval,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    expected = approval_resolution_intent_for(
        approval,
        decision=decision,
        resolution_request_digest=resolution_request_digest,
        reviewed_approval_digest=reviewed_approval_digest,
        pause_resolved_at=pause_resolved_at,
        approved_arguments=approved_arguments,
    )
    current = pending_approval_reader.approval_resolution_intent_from_checkpoint(
        copied, redactor=redactor
    )
    if current is not None:
        require_resolution_intent_matches_approval(current, approval=approval)
        if current.decision is not decision:
            raise RuntimeError(
                "Tool approval was already claimed with a different resolution decision."
            )
        if current.resolution_request_digest != resolution_request_digest:
            raise RuntimeError(
                "Tool approval was already claimed with a different resolution request."
            )
        if current.reviewed_approval_digest != reviewed_approval_digest:
            raise RuntimeError("Tool approval cannot replace its accepted content binding.")
        if current.approved_arguments != approved_arguments:
            raise RuntimeError("Tool approval cannot replace its approved arguments.")
        expected = current
    elif knowledge_coverage is not None:
        from cayu.knowledge._approved_call_check import KNOWLEDGE_COVERAGE_CHECKPOINT_KEY

        copied[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY] = copy_durable_json_value(
            dict(knowledge_coverage), "approval_resolution_knowledge"
        )
    copied[pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY] = expected.model_dump(
        mode="json"
    )
    return copied


# What Cayu writes into a resolution's metadata that is the decision itself: the fields that
# are published under every secret scope, or None for all of them.
_PUBLIC_RESOLUTION_METADATA: Mapping[str, frozenset[str] | None] = MappingProxyType(
    {
        # The routing beside these comes from the policy, which can derive it from arguments.
        BUSINESS_APPROVAL_RESOLUTION_METADATA_KEY: frozenset(
            {"kind", "outcome", "approver_id", "approver_tier", "condition_text"}
        ),
        TOOL_AUTHORIZATION_GRANT_METADATA_KEY: frozenset({"grant_id", "scope_kind", "scope_id"}),
        APPROVAL_REVISION_METADATA_KEY: None,
        USER_INPUT_DECISION_REASON_KEY: None,
    }
)


def _metadata_without_private_output(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep the application's keys, and of Cayu's own only those that are known as public."""

    public: dict[str, Any] = {}
    for key, value in metadata.items():
        if key.startswith(("cayu:", "cayu.")):
            if key not in _PUBLIC_RESOLUTION_METADATA:
                continue
            fields = _PUBLIC_RESOLUTION_METADATA[key]
            if fields is not None:
                if type(value) is not dict:
                    continue
                value = {name: item for name, item in value.items() if name in fields}
        public[key] = value
    return public


def public_resolution_audit_fields(
    *,
    secret_resolution_scope: SecretResolutionScope,
    reason: str | None,
    metadata: dict[str, Any],
    redactor: SecretRedactor,
) -> dict[str, Any]:
    """Project what a person wrote with a decision, whatever the secret scope.

    What the application's ``secret_redactor`` recognizes is redacted; a vault's value isn't
    recognized. Unlike policy output, a person's own words aren't derived from private
    arguments, so a vault is no reason to withhold them. What Cayu adds to the metadata from
    the policy is withheld as policy output is, unless the scope is static.
    """

    if secret_resolution_scope != "static":
        metadata = _metadata_without_private_output(metadata)

    return {
        "reason": None if reason is None else redactor.redact_text(reason),
        **bounded_resolution_metadata_payload(metadata, redactor=redactor),
    }


_MANUAL_RECOVERY_SECRET_SCOPE_UNAVAILABLE = (
    "Externally verified tool output is unavailable because the invocation "
    "secret scope could not be reconstructed."
)


def public_manual_recovery_result(
    result: ToolResult,
    *,
    secret_resolution_scope: SecretResolutionScope,
) -> ToolResult:
    """Fail closed when recovery cannot positively prove a static secret scope."""

    if secret_resolution_scope == "static":
        return result.model_copy(deep=True)
    return ToolResult(
        content=_MANUAL_RECOVERY_SECRET_SCOPE_UNAVAILABLE,
        structured={
            "error": "invalid_tool_output",
            "manual_recovery": True,
            "outcome_unknown": False,
            "reason": "invocation_secret_scope_unavailable",
        },
        is_error=result.is_error,
    )


def approval_revision_field(metadata: dict[str, Any]) -> dict[str, Any]:
    """Publish a declared approval revision outside the bounded audit metadata.

    The request validated the declaration as digest tokens, so it carries no
    content and is published whatever the secret scope or metadata size.
    """

    revision = validate_approval_revision_metadata(metadata)
    return {} if revision is None else {"approval_revision": revision.model_dump(mode="json")}


def bounded_resolution_metadata_payload(
    metadata: dict[str, Any],
    *,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    """Return bounded, redacted audit metadata without touching identity fields.

    The fields of a business approval come first, each bounded by itself, then Cayu's other
    keys. What the application added gets the space that is left, whatever its keys are.
    """

    public: dict[str, Any] = {}
    truncated = False

    def add(target: dict[str, Any], part: dict[str, Any], max_bytes: int) -> None:
        nonlocal truncated
        if not part:
            return
        evidence = tool_results.portable_result_evidence(
            part, redactor=redactor, max_bytes=max_bytes
        )
        if evidence.included and type(evidence.value) is dict:
            target.update(evidence.value)
        truncated = truncated or evidence.incomplete

    limit = tool_results._MAX_PORTABLE_EVIDENCE_UTF8_BYTES

    def space_left() -> int:
        return max(limit - compact_json_utf8_size(public), 0)

    added: dict[str, dict[str, Any]] = {}
    for key, fields in _BUSINESS_APPROVAL_FIELDS.items():
        value = metadata.get(key)
        if type(value) is dict:
            public[key] = {}
            for name in fields:
                if name in value:
                    add(public[key], {name: value[name]}, limit)
            added[key] = {name: item for name, item in value.items() if name not in fields}
    others = {key: value for key, value in metadata.items() if key not in added}
    cayus = {key: value for key, value in others.items() if key.startswith(("cayu:", "cayu."))}
    add(public, cayus, space_left())
    for key, part in added.items():
        add(public[key], part, space_left())
    add(public, {key: others[key] for key in others if key not in cayus}, space_left())
    payload: dict[str, Any] = {"metadata": public}
    if truncated:
        payload["metadata_truncated"] = True
    return payload


def bounded_pending_approval_event_payload(
    approval: PendingToolApproval,
    *,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    """Return an event-safe approval copy with bounded policy metadata.

    The checkpoint remains the authority for resumption. The event copy is
    intentionally bounded because policy metadata is adapter-owned and may
    otherwise turn an audit event into an unbounded storage surface.
    """

    if type(approval) is not PendingToolApproval:
        raise TypeError("approval must be a PendingToolApproval.")
    publish_arguments = approval.publish_arguments is True
    payload = approval.model_dump(
        mode="json",
        exclude={"publish_arguments"},
        warnings=False,
    )
    payload["structured_output"] = public_structured_output_payload(approval.structured_output)
    # Secret-scope provenance is private checkpoint evidence, not public
    # approval content.  Only a positively static scope proves that a policy's
    # argument-derived output cannot become a late-resolved workload secret.
    payload.pop("secret_resolution_scope", None)
    payload.pop("run_limit_accounting", None)
    publish_policy_output = approval.secret_resolution_scope == "static" and publish_arguments
    # Pause events precede execution, so arguments remain private even when
    # static scope permits publishing bounded policy output. Keep this payload
    # canonical before recording a paired terminal decision.
    payload.pop("arguments", None)
    payload[tool_argument_publication.ARGUMENTS_STATE_FIELD] = "quarantined"
    if not publish_policy_output:
        payload.pop("reason", None)
        payload.pop("metadata", None)
    bounded = (
        bounded_resolution_metadata_payload(approval.metadata, redactor=redactor)
        if publish_policy_output
        else {}
    )
    if publish_policy_output:
        payload["metadata"] = bounded["metadata"]
    truncated_tool_call_ids: list[str] = []
    tool_calls = payload.get("tool_calls")
    if type(tool_calls) is not list:
        raise TypeError("Pending approval event payload must contain tool_calls.")
    for index, pending_call in enumerate(approval.tool_calls):
        raw_call = tool_calls[index]
        if type(raw_call) is not dict:
            raise TypeError("Pending approval event tool calls must be objects.")
        raw_call.pop("model_tool_name", None)
        raw_call.pop("targeted_tool_grant_id", None)
        raw_call.pop("targeted_tool_invocation", None)
        raw_call.pop("targeted_tool_rejection", None)
        raw_call.pop("literal_redaction_marker", None)
        raw_call.pop("arguments", None)
        for run in raw_call.get("planned_runs", ()):
            run.pop("arguments", None)
            if not publish_policy_output:
                run.pop("reason", None)
        raw_call[tool_argument_publication.ARGUMENTS_STATE_FIELD] = "quarantined"
        if not publish_policy_output:
            raw_call.pop("reason", None)
            raw_call.pop("metadata", None)
            if pending_approval_reader.call_is_held(pending_call):
                # The runtime's own mark, which the call's own terminal publishes too.
                held_in = pending_call.metadata[HELD_TOOL_CALL_KEY]
                raw_call["metadata"] = {HELD_TOOL_CALL_KEY: held_in}
            continue
        call_metadata = bounded_resolution_metadata_payload(
            pending_call.metadata,
            redactor=redactor,
        )
        raw_call["metadata"] = call_metadata["metadata"]
        if call_metadata.get("metadata_truncated") is True:
            truncated_tool_call_ids.append(pending_call.tool_call_id)
    result: dict[str, Any] = {"approval": payload}
    if approval.execution_profile_fingerprint is not None:
        result[_EXECUTION_PROFILE_FINGERPRINT_FIELD] = approval.execution_profile_fingerprint
    if publish_policy_output and bounded.get("metadata_truncated") is True:
        result["approval_metadata_truncated"] = True
    if truncated_tool_call_ids:
        result["tool_call_metadata_truncated"] = truncated_tool_call_ids
    return result


def public_policy_denial_result(
    *,
    secret_resolution_scope: Literal["static", "dynamic", "unknown"],
    policy_result: ToolPolicyResult,
    publish_arguments: bool = True,
    tool_schema: Mapping[str, Any] | None = None,
) -> ToolPolicyResult:
    """Remove argument-derived denial output without positive static evidence.

    Without that evidence the model still learns which declared argument an
    argument rule rejected and why, from runtime-owned text only.
    """

    if secret_resolution_scope not in {"static", "dynamic", "unknown"}:
        raise ValueError("secret_resolution_scope must be static, dynamic, or unknown.")
    if type(policy_result) is not ToolPolicyResult:
        raise TypeError("policy_result must be a ToolPolicyResult.")
    if type(publish_arguments) is not bool:
        raise TypeError("publish_arguments must be a bool.")
    if policy_result.decision is not ToolPolicyDecision.DENY:
        raise ValueError("Public policy result must be a denial.")
    # The policy's own name is a declared name, not call content, so it stays
    # published wherever the rest of the metadata is withheld.
    name = policy_name_from_metadata(policy_result.metadata)
    named = {} if name is None else {POLICY_NAME_METADATA_KEY: name}
    if policy_result.command_denial_code is not None:
        code = policy_result.command_denial_code
        return ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason=COMMAND_DENIAL_HINTS[code],
            metadata={"command_denial_code": code.value, **named},
            command_denial_code=code,
        )
    if secret_resolution_scope == "static" and publish_arguments:
        return policy_result.model_copy(deep=True)
    parameter_denial = _public_parameter_denial(policy_result.metadata, tool_schema)
    if parameter_denial is not None:
        return parameter_denial.model_copy(
            update={"metadata": {**parameter_denial.metadata, **named}}
        )
    return ToolPolicyResult(decision=ToolPolicyDecision.DENY, metadata=named)


# Runtime-owned text for argument-rule denials. Only the violation category and
# a parameter name the tool's own schema declares are published, never values.
_PARAMETER_DENIAL_HINTS = MappingProxyType(
    {
        "missing": "Tool call denied by policy: required argument {parameter} is missing.",
        "empty": "Tool call denied by policy: argument {parameter} must not be empty.",
        "wrong_type": "Tool call denied by policy: argument {parameter} has the wrong type.",
        "disallowed_value": (
            "Tool call denied by policy: argument {parameter} is not one of the values "
            "this policy allows."
        ),
        "denied_pattern": (
            "Tool call denied by policy: argument {parameter} matches a pattern this policy denies."
        ),
    }
)
_PUBLIC_PARAMETER_MAX_CHARS = 128


def _public_parameter_denial(
    metadata: Mapping[str, Any],
    tool_schema: Mapping[str, Any] | None,
) -> ToolPolicyResult | None:
    """Publish a closed argument-rule category for a parameter the tool schema declares.

    Metadata is policy output and may be forged, so neither field is trusted:
    the category must be one of the closed hints, and the parameter path must
    name properties the tool already publishes to the model in its schema.
    """

    violation = metadata.get("violation")
    parameter = metadata.get("parameter")
    if (
        type(violation) is not str
        or violation not in _PARAMETER_DENIAL_HINTS
        or type(parameter) is not str
        or not _schema_declares_parameter(tool_schema, parameter)
    ):
        return None
    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=_PARAMETER_DENIAL_HINTS[violation].format(parameter=f"'{parameter}'"),
        metadata={"parameter": parameter, "violation": violation},
    )


def _schema_declares_parameter(tool_schema: Mapping[str, Any] | None, parameter: str) -> bool:
    if (
        tool_schema is None
        or not parameter
        or len(parameter) > _PUBLIC_PARAMETER_MAX_CHARS
        or not parameter.isprintable()
        or "'" in parameter
    ):
        return False
    schema: object = tool_schema
    for segment in parameter.split("."):
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        if not isinstance(properties, Mapping) or segment not in properties:
            return False
        schema = properties[segment]
    return True


async def checkpoint_without_pending_approval(
    session_store: SessionStore,
    session_id: str,
) -> dict[str, Any]:
    """Copy a session checkpoint without its pending approval marker."""
    checkpoint = await session_store.load_checkpoint(session_id)
    copied = {} if checkpoint is None else copy_durable_json_value(checkpoint, "checkpoint")
    copied.pop(pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY, None)
    return copied


def _checkpoint_with_exact_pending_approval_round(
    checkpoint: dict[str, Any] | None,
    *,
    approval: PendingToolApproval,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> dict[str, Any]:
    copied = {} if checkpoint is None else copy_durable_json_value(checkpoint, "checkpoint")
    current_approval = pending_approval_reader._pending_approval_from_owned_checkpoint(
        None, copied, redactor=redactor
    )
    if current_approval != approval:
        raise RuntimeError("Pending tool approval changed before exact checkpoint clearing.")
    current_round = pending_round_reader._pending_tool_round_from_owned_checkpoint(
        None,
        copied,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    if current_round is None or current_round.policy_state != "planned":
        raise RuntimeError("Pending tool approval has no policy-planned round to clear.")
    if (
        current_round.tool_round_id != approval.tool_round_id
        or current_round.model_step_id != approval.model_step_id
        or current_round.model_attempt_id != approval.model_attempt_id
        or [call.model_dump(mode="json") for call in current_round.tool_calls]
        != [call.model_dump(mode="json") for call in approval.tool_calls]
    ):
        raise RuntimeError("Pending tool approval round changed before exact checkpoint clearing.")
    intent = pending_approval_reader._approval_resolution_intent_from_owned_checkpoint(
        copied, redactor=redactor
    )
    if intent is not None:
        require_resolution_intent_matches_approval(intent, approval=approval)
    return copied


def checkpoint_without_exact_pending_approval(
    checkpoint: dict[str, Any] | None,
    *,
    approval: PendingToolApproval,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> dict[str, Any]:
    """Clear only the exact approval while retaining its planned round."""

    copied = _checkpoint_with_exact_pending_approval_round(
        checkpoint,
        approval=approval,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    copied.pop(pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
    copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY, None)
    return copied


def checkpoint_without_exact_pending_approval_round(
    checkpoint: dict[str, Any] | None,
    *,
    approval: PendingToolApproval,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> dict[str, Any]:
    """Clear only the exact paired approval and policy-planned round."""

    copied = _checkpoint_with_exact_pending_approval_round(
        checkpoint,
        approval=approval,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    copied.pop(pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
    copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY, None)
    copied.pop(pending_approval_reader.APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY, None)
    copied.pop(pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY)
    return copied


def pending_approval_expired(approval: PendingToolApproval, now: datetime) -> bool:
    """Whether a pending approval's window has closed at ``now``.

    Pure access-time check (no daemon); the resolution winner evaluates it
    after the atomic status claim. A future lifecycle sweep can
    call this on interrupted sessions to proactively deny expired approvals.
    """
    return approval.expires_at is not None and now >= approval.expires_at


class ApprovalResolutionHistory(NamedTuple):
    has_resolution_attempt: bool
    has_denied_result: bool
    has_approved_call: bool
    has_executed_or_recovered_result: bool
    has_nonexecuting_approval_resolution: bool
    first_resume_index: int | None

    @property
    def has_resolution_activity(self) -> bool:
        """Whether durable history proves that an approval resolution already progressed."""

        return self.has_resolution_attempt or self.has_denied_result or self.has_granted_activity

    @property
    def has_granted_activity(self) -> bool:
        """The approval was already granted or produced executed results.

        Expiry gates only the FIRST grant: a retry after a mid-run crash
        re-resolves an approval that was authorized in-window, so coercing it
        to a denial would contradict the recorded grant (and deadlock against
        ``validate_retry_decision``).
        """
        return (
            self.has_approved_call
            or self.has_executed_or_recovered_result
            or self.has_nonexecuting_approval_resolution
        )


class ToolApprovalManualRecoveryRequired(RuntimeError):
    def __init__(self, *, tool_call_id: str, tool_name: str) -> None:
        super().__init__(
            "Tool approval cannot be retried automatically because a tool call "
            f"started without a terminal result: {tool_call_id} ({tool_name})."
        )
        self.tool_call_id = tool_call_id
        self.tool_name = tool_name


class RoundToolManualRecoveryRequired(RuntimeError):
    def __init__(self, *, tool_call_id: str, tool_name: str) -> None:
        super().__init__(
            "A paused round cannot be resumed automatically because a tool call started "
            f"without a terminal result: {tool_call_id} ({tool_name})."
        )
        self.tool_call_id = tool_call_id
        self.tool_name = tool_name


def resumed_event(
    *,
    session: Session,
    agent_name: str,
    environment_name: str | None,
    approval: PendingToolApproval,
    decision: ToolApprovalDecision,
    release_identity: ReleaseIdentity | None,
    resolved_by: ResolutionActor | None = None,
    expired: bool = False,
    reason: str | None = None,
    finishing: bool = False,
) -> Event:
    event = Event(
        type=EventType.SESSION_RESUMED,
        session_id=session.id,
        agent_name=agent_name,
        environment_name=environment_name,
        payload={
            "run_epoch": session.run_epoch,
            "model_step_id": approval.model_step_id,
            "model_attempt_id": approval.model_attempt_id,
            "tool_round_id": approval.tool_round_id,
            "agent_name": agent_name,
            "approval_id": approval.approval_id,
            "tool_call_id": approval.tool_call_id,
            "decision": decision.value,
            **(
                {_EXECUTION_PROFILE_FINGERPRINT_FIELD: (approval.execution_profile_fingerprint)}
                if approval.execution_profile_fingerprint is not None
                else {}
            ),
            "resolved_by": resolution_actor_payload(resolved_by),
            **(
                {"finished_by": resolution_actor_payload(recovery_resolution_actor())}
                if finishing
                else {}
            ),
            "expired": expired,
            "reason": reason,
            **release_event_fields(release_identity),
        },
    )
    return event_with_runtime_payload_authority(
        event,
        "model_step_id",
        "model_attempt_id",
        "tool_round_id",
        "approval_id",
        *(
            (_EXECUTION_PROFILE_FINGERPRINT_FIELD,)
            if approval.execution_profile_fingerprint is not None
            else ()
        ),
    )


def cleared_event(
    *,
    session: Session,
    agent_name: str,
    environment_name: str | None,
    approval: PendingToolApproval,
) -> Event:
    event = Event(
        type=EventType.SESSION_CHECKPOINTED,
        session_id=session.id,
        agent_name=agent_name,
        environment_name=environment_name,
        payload={
            "model_step_id": approval.model_step_id,
            "model_attempt_id": approval.model_attempt_id,
            "tool_round_id": approval.tool_round_id,
            "checkpoint": pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
            "approval_id": approval.approval_id,
            "tool_call_id": approval.tool_call_id,
            "cleared": True,
        },
    )
    return event_with_runtime_payload_authority(
        event,
        "model_step_id",
        "model_attempt_id",
        "tool_round_id",
        "approval_id",
    )


def checkpoint_for_fork(
    *,
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if checkpoint is None:
        return None
    copied_checkpoint = copy_durable_json_value(checkpoint, "checkpoint")
    pending_approval = pending_approval_reader.pending_approval_from_checkpoint(copied_checkpoint)
    if pending_approval is not None:
        raise RuntimeError(
            "Session awaiting tool approval cannot be forked; resolve it with "
            "resolve_tool_approval(...) first."
        )
    return copied_checkpoint


def approval_denied_tool_result(
    request: ToolApprovalRequest,
    *,
    approval: PendingToolApproval,
    tool_call: runtime_records.ToolCallRequest,
    approval_required: bool,
) -> ToolResult:
    if request.reason:
        reason = request.reason
        if approval_required:
            content = f"Tool call denied by approval: {request.reason}"
        else:
            content = (
                "Tool call skipped because approval was denied for the same tool round: "
                f"{request.reason}"
            )
    elif approval_required:
        reason = "Tool call denied by approval."
        content = reason
    else:
        reason = "Tool call skipped because approval was denied for the same tool round."
        content = reason

    return ToolResult(
        content=content,
        structured={
            "model_step_id": approval.model_step_id,
            "model_attempt_id": approval.model_attempt_id,
            "tool_round_id": approval.tool_round_id,
            "decision": request.decision.value,
            "approval_id": approval.approval_id,
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "approval_required": approval_required,
            "denied_by_approval": approval_required,
            "skipped_due_to_approval_denial": not approval_required,
            "denied_tool_call_id": approval.tool_call_id,
            "denied_tool_name": approval.tool_name,
            "reason": reason,
            "metadata": request.metadata,
        },
        is_error=True,
    )


def user_input_resume_events(events: list[Event], input_id: str) -> list[Event]:
    """Return only the events belonging to a user-input pause's resume attempts.

    User-input round terminal events carry no ``approval_id``, and tool-call ids are only unique
    within one assistant message — not per session — so a round's events cannot be identified by
    id alone. The round runs no tools before it pauses, so every ``started``/terminal event for
    the round is emitted AFTER the pause boundary; events before it — prior rounds that may reuse
    the same ids — are excluded.

    The boundary is the FIRST event that marks this pause: either ``session.awaiting_user_input``
    (payload ``input_id``) or a ``session.interrupted`` carrying ``user_input.input_id`` for it
    (or, for a sleep, the ``wake_id`` of its ``wake_scheduled`` stop).
    Both are accepted because a bounded recovery window may begin at the terminal
    ``session.interrupted`` evidence rather than the earlier atomic open publication. The
    ``pending_user_input`` checkpoint and awaiting event cannot split: the exact user-input-open
    receipt publishes them together. Anchoring on the terminal pause too keeps the retry ledger
    scoped rather than empty, which would re-run an already-completed sibling.
    """
    for index, event in enumerate(events):
        if _event_marks_user_input_pause(event, input_id):
            return events[index + 1 :]
    return []


def _event_marks_user_input_pause(event: Event, input_id: str) -> bool:
    if event.type == EventType.SESSION_AWAITING_USER_INPUT:
        return event.payload.get("input_id") == input_id
    if event.type == EventType.SESSION_INTERRUPTED:
        user_input = event.payload.get("user_input")
        # A sleep opens its pause with its own ``wake_scheduled`` stop.
        return (
            isinstance(user_input, dict) and user_input.get("input_id") == input_id
        ) or event.payload.get("wake_id") == input_id
    return False


def recorded_round_tool_outcomes(
    *,
    events: list[Event],
    pending_calls: list[PendingToolCallApproval],
    input_id: str,
    tool_round_identity: ToolRoundIdentity,
    staged_terminals: list[tool_round_recovery.StagedToolCallTerminal] | None = None,
    answered_by_runtime: Callable[[PendingToolCallApproval], bool] = lambda _call: False,
    started_again: set[str] | None = None,
) -> dict[str, runtime_records.ToolCallOutcome]:
    """Reconstruct already-recorded terminal outcomes for a paused user-input round, keyed by
    ``tool_call_id``, scoped to the pause's resume window (see ``user_input_resume_events``).

    Lets a retried resume skip re-executing a tool that already completed before a mid-resume
    failure, without colliding with a prior round that reused the same ids. A call
    ``answered_by_runtime`` names (a simulated call, which runs nothing) is answered again
    instead of being handed to manual recovery; its id joins ``started_again`` so the
    answer is published without a second start.
    """
    identity = copy_tool_round_identity(tool_round_identity)
    pending_by_id = {call.tool_call_id: call for call in pending_calls}
    resume_events = user_input_resume_events(events, input_id)
    ledger = resume_ledger.scan_tool_call_events(
        events=resume_events,
        pending_calls=pending_calls,
        in_scope=lambda event: identity.matches_payload(event.payload),
        candidate_scope=lambda event: (
            identity.matches_payload(event.payload) or event.payload.get("input_id") == input_id
        ),
        terminal_event_types=_USER_INPUT_ROUND_TERMINAL_EVENT_TYPES,
    )
    if ledger.scope_conflicting:
        raise resume_ledger.ToolCallEvidenceConflict(
            "User-input recovery evidence contains a call outside the pending tool round."
        )
    staged_ids = _validated_staged_terminal_ids(
        staged_terminals,
        pending_by_id=pending_by_id,
        identity=identity,
        pause_field="input_id",
        pause_id=input_id,
        recorded_outcomes=ledger.outcomes,
        durable_events=resume_events,
        conflicting_ids=ledger.conflicting_ids,
    )
    # A tool that started on a prior resume attempt but has no terminal event (a crash mid-tool)
    # cannot be safely re-run — fail loudly instead of silently double-executing a side effect.
    for tool_call_id in ledger.started_without_terminal_ids:
        if tool_call_id in staged_ids:
            continue
        if answered_by_runtime(pending_by_id[tool_call_id]):
            if started_again is not None:
                started_again.add(tool_call_id)
            continue
        pending_call = pending_by_id[tool_call_id]
        raise RoundToolManualRecoveryRequired(
            tool_call_id=tool_call_id,
            tool_name=pending_call.tool_name,
        )
    return ledger.outcomes


def recorded_tool_outcomes(
    *,
    events: list[Event],
    approval: PendingToolApproval,
    staged_terminals: list[tool_round_recovery.StagedToolCallTerminal] | None = None,
    answered_by_runtime: Callable[[PendingToolCallApproval], bool] = lambda _call: False,
    started_again: set[str] | None = None,
) -> dict[str, runtime_records.ToolCallOutcome]:
    """Recorded outcomes of an approval round; see ``recorded_round_tool_outcomes``."""

    identity = _approval_tool_round_identity(approval)
    pending_calls = pending_round_tool_calls(approval)
    pending_by_id = {call.tool_call_id: call for call in pending_calls}
    ledger = resume_ledger.scan_tool_call_events(
        events=events,
        pending_calls=pending_calls,
        in_scope=lambda event: (
            event.payload.get("approval_id") == approval.approval_id
            and identity.matches_payload(event.payload)
        ),
        candidate_scope=lambda event: (
            identity.matches_payload(event.payload)
            or event.payload.get("approval_id") == approval.approval_id
        ),
        terminal_event_types=_APPROVAL_TERMINAL_EVENT_TYPES,
    )
    if ledger.scope_conflicting:
        raise resume_ledger.ToolCallEvidenceConflict(
            "Tool approval evidence contains a call outside the pending tool round."
        )
    staged_ids = _validated_staged_terminal_ids(
        staged_terminals,
        pending_by_id=pending_by_id,
        identity=identity,
        pause_field="approval_id",
        pause_id=approval.approval_id,
        recorded_outcomes=ledger.outcomes,
        durable_events=events,
        conflicting_ids=ledger.conflicting_ids,
    )

    for tool_call_id in ledger.started_without_terminal_ids:
        if tool_call_id in staged_ids:
            continue
        if answered_by_runtime(pending_by_id[tool_call_id]):
            if started_again is not None:
                started_again.add(tool_call_id)
            continue
        pending_tool_call = pending_by_id[tool_call_id]
        raise ToolApprovalManualRecoveryRequired(
            tool_call_id=tool_call_id,
            tool_name=pending_tool_call.tool_name,
        )

    return ledger.outcomes


def _validated_staged_terminal_ids(
    staged_terminals: list[tool_round_recovery.StagedToolCallTerminal] | None,
    *,
    pending_by_id: dict[str, PendingToolCallApproval],
    identity: ToolRoundIdentity,
    pause_field: Literal["approval_id", "input_id"],
    pause_id: str,
    recorded_outcomes: dict[str, runtime_records.ToolCallOutcome],
    durable_events: list[Event],
    conflicting_ids: set[str],
) -> set[str]:
    """Return only positively owned private terminals for retry classification."""

    if staged_terminals is None:
        return set()
    staged_ids: set[str] = set()
    for candidate in staged_terminals:
        staged = tool_round_recovery.StagedToolCallTerminal.model_validate(
            candidate.model_dump(mode="json")
        )
        pending_call = pending_by_id.get(staged.tool_call_id)
        if (
            pending_call is None
            or staged.tool_call_id in staged_ids
            or staged.tool_call_id in conflicting_ids
            or staged.event.tool_name != pending_call.tool_name
            or not identity.matches_payload(staged.event.payload)
            or staged.event.payload.get(pause_field) != pause_id
        ):
            raise resume_ledger.ToolCallEvidenceConflict(
                "Private staged terminal evidence conflicts with its paused tool round."
            )
        recorded = recorded_outcomes.get(staged.tool_call_id)
        if recorded is not None:
            staged_outcome = resume_ledger.tool_call_outcome_from_terminal_event(
                event=staged.event,
                pending_tool_call=pending_call,
            )
            durable_matches = [event for event in durable_events if event.id == staged.event.id]
            if (
                recorded != staged_outcome
                or len(durable_matches) != 1
                or durable_matches[0] != staged.event
            ):
                raise resume_ledger.ToolCallEvidenceConflict(
                    "Durable and staged terminal evidence conflict for one paused tool call."
                )
        staged_ids.add(staged.tool_call_id)
    return staged_ids


def decided_too_late(
    approval: PendingToolApproval,
    intent: pending_approval_reader.ApprovalResolutionIntent | None,
    now: datetime,
) -> bool:
    """Whether a decision on ``approval`` is the expiry's denial.

    A stored decision is judged at its own time, never at the clock of whoever asks again.
    ``now`` is for one that isn't stored yet, or was stored without its time.
    """

    decided_at = None if intent is None else intent.pause_resolved_at
    return pending_approval_expired(approval, decided_at or now)


def claimed_approval_decision(
    approval: PendingToolApproval,
    intent: pending_approval_reader.ApprovalResolutionIntent,
    now: datetime,
) -> ApprovalDecision:
    """What the stored decision on ``approval`` says, before any event does."""

    if decided_too_late(approval, intent, now):
        return "expired"
    return "approved" if intent.decision is ToolApprovalDecision.APPROVE else "denied"


def claimed_decision_record(
    approval: PendingToolApproval, checkpoint: dict[str, Any] | None, now: datetime
) -> dict[str, Any] | None:
    """The stored decision on ``approval`` for the close that ends it, if there is one."""

    intent = pending_approval_reader.approval_resolution_intent_from_checkpoint(checkpoint)
    if intent is None:
        return None
    decision = claimed_approval_decision(approval, intent, now)
    # Kept redacted beside the decision. A decision stored without it names nobody.
    stored = (checkpoint or {}).get(
        pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY
    )
    request = stored.get("request") if type(stored) is dict else None
    request = request if type(request) is dict else {}
    actor = request.get("resolved_by")
    if type(actor) is dict:
        # Events never carry an actor's claims, which are kept empty here anyway.
        actor = {key: value for key, value in actor.items() if key != "claims"}
    expired = decision == "expired"
    return {
        "decision": decision,
        "decided_at": (
            None if intent.pause_resolved_at is None else intent.pause_resolved_at.isoformat()
        ),
        "resolved_by": (resolution_actor_payload(expiry_resolution_actor()) if expired else actor),
        "reason": None if expired else request.get("reason"),
        "changed_by_approver": intent.approved_arguments is not None,
    }


def claim_stores_denial(
    decision: ToolApprovalDecision,
    approval: PendingToolApproval,
    intent: pending_approval_reader.ApprovalResolutionIntent | None,
    history: ApprovalResolutionHistory | None,
    now: datetime,
    *,
    can_store: bool,
) -> bool:
    """Whether the decision stored once ``decision`` is claimed never runs a call.

    ``intent`` is the one stored already, which a claim keeps; without it the claim stores
    ``decision`` if it ``can_store`` one. ``history`` is None when it couldn't be read.
    """

    if intent is None:
        if not can_store:
            return False
        stored, decided_at = decision, now
    else:
        stored, decided_at = intent.decision, intent.pause_resolved_at
    return stored is ToolApprovalDecision.DENY or (
        decided_at is not None
        and history is not None
        and not history.has_granted_activity
        and pending_approval_expired(approval, decided_at)
    )


def accepted_resolution(
    request: ToolApprovalRequest,
    approval: PendingToolApproval,
    intent: pending_approval_reader.ApprovalResolutionIntent | None,
    now: datetime,
) -> tuple[ToolApprovalRequest, bool]:
    """What the round carries out for ``request``, and whether that is the expiry's denial.

    Every repeat gets the answer of the first one (``decided_too_late``).
    """

    if not decided_too_late(approval, intent, now):
        return request, False
    assert approval.expires_at is not None
    # The revision belongs to the original request, not the expiry denial.
    metadata = copy_durable_metadata(request.metadata)
    metadata.pop(APPROVAL_REVISION_METADATA_KEY, None)
    denial = ToolApprovalRequest(
        session_id=request.session_id,
        task_worker_id=request.task_worker_id,
        task_handoff_id=request.task_handoff_id,
        approval_id=request.approval_id,
        tool_round_id=request.tool_round_id,
        tool_call_id=request.tool_call_id,
        decision=ToolApprovalDecision.DENY,
        reason=f"Tool approval expired at {approval.expires_at.isoformat()}.",
        metadata=metadata,
        resolved_by=expiry_resolution_actor(),
        max_steps=request.max_steps,
        limits=request.limits,
        budget_limits=request.budget_limits,
        retry_policy=request.retry_policy,
        structured_output=request.structured_output,
        thinking=request.thinking,
        loop_policies=request.loop_policies,
    )
    return denial, True


def approval_resolution_history(
    *,
    events: list[Event],
    approval: PendingToolApproval,
) -> ApprovalResolutionHistory:
    identity = _approval_tool_round_identity(approval)
    has_resolution_attempt = False
    has_denied_result = False
    has_approved_call = False
    has_executed_or_recovered_result = False
    has_nonexecuting_approval_resolution = False
    first_resume_index: int | None = None

    for index, event in enumerate(events):
        if event.type not in _APPROVAL_HISTORY_EVENT_TYPES:
            continue
        approval_matches = event.payload.get("approval_id") == approval.approval_id
        identity_matches = identity.matches_payload(event.payload)
        if not approval_matches and not identity_matches:
            continue
        if not approval_matches or not identity_matches:
            raise resume_ledger.ToolCallEvidenceConflict(
                "Tool approval history contains contradictory execution identity."
            )
        if event.type == EventType.SESSION_RESUMED:
            if (
                event.payload.get("tool_call_id") != approval.tool_call_id
                or event.agent_name != approval.agent_name
                or event.environment_name != approval.environment_name
            ):
                raise resume_ledger.ToolCallEvidenceConflict(
                    "Tool approval history contains a contradictory resolution attempt."
                )
            if first_resume_index is None:
                first_resume_index = index
            has_resolution_attempt = True
            continue
        try:
            pending_tool_call_for_approval_event(
                event=event,
                approval=approval,
            )
        except ValueError:
            raise resume_ledger.ToolCallEvidenceConflict(
                "Tool approval history contains a contradictory tool-call descriptor."
            ) from None
        if event.type == EventType.TOOL_CALL_APPROVAL_EXPIRED:
            has_resolution_attempt = True
        elif event.type == EventType.TOOL_CALL_APPROVAL_DENIED:
            has_denied_result = True
        elif event.type == EventType.TOOL_CALL_APPROVED:
            has_approved_call = True
        elif event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}:
            has_executed_or_recovered_result = True
        elif (
            event.type == EventType.TOOL_CALL_BLOCKED
            and event.payload.get("blocked_by") == "policy_evaluation_ambiguous"
            and event.payload.get("requested_decision") == ToolApprovalDecision.APPROVE.value
        ):
            has_nonexecuting_approval_resolution = True

    return ApprovalResolutionHistory(
        has_resolution_attempt=has_resolution_attempt,
        has_denied_result=has_denied_result,
        has_approved_call=has_approved_call,
        has_executed_or_recovered_result=has_executed_or_recovered_result,
        has_nonexecuting_approval_resolution=has_nonexecuting_approval_resolution,
        first_resume_index=first_resume_index,
    )


def validate_retry_decision(
    *,
    history: ApprovalResolutionHistory,
    approval: PendingToolApproval,
    decision: ToolApprovalDecision,
) -> None:
    if decision == ToolApprovalDecision.APPROVE and history.has_denied_result:
        raise RuntimeError(
            "Tool approval was already denied and cannot be retried as approved: "
            f"{approval.approval_id}"
        )
    if decision == ToolApprovalDecision.DENY and history.has_granted_activity:
        raise RuntimeError(
            "Tool approval already has approved or executed tool results and "
            f"cannot be retried as denied: {approval.approval_id}"
        )


def pending_tool_call_for_recovery(
    *,
    approval: PendingToolApproval,
    tool_call_id: str,
) -> PendingToolCallApproval:
    for pending_tool_call in pending_round_tool_calls(approval):
        if pending_tool_call.tool_call_id == tool_call_id:
            return pending_tool_call
    raise ValueError(f"Tool call is not part of the pending approval: {tool_call_id}")


def validate_recovery_target(
    *,
    events: list[Event],
    approval: PendingToolApproval,
    tool_call_id: str,
) -> None:
    identity = _approval_tool_round_identity(approval)
    pending_tool_call = pending_tool_call_for_recovery(
        approval=approval,
        tool_call_id=tool_call_id,
    )
    state = resume_ledger.tool_call_recovery_state(
        events=events,
        pending_calls=pending_round_tool_calls(approval),
        tool_call_id=pending_tool_call.tool_call_id,
        in_scope=lambda event: (
            event.payload.get("approval_id") == approval.approval_id
            and identity.matches_payload(event.payload)
        ),
        candidate_scope=lambda event: (
            identity.matches_payload(event.payload)
            or event.payload.get("approval_id") == approval.approval_id
        ),
        terminal_event_types=_APPROVAL_TERMINAL_EVENT_TYPES,
    )

    if state.conflicting:
        return
    if state.terminal:
        raise RuntimeError(
            f"Tool call already has a terminal event and does not need recovery: {tool_call_id}"
        )
    if not state.started:
        raise RuntimeError(
            f"Tool approval recovery requires a recorded tool.call.started event: {tool_call_id}"
        )


def round_tool_call_for_recovery(
    *,
    pending_calls: list[PendingToolCallApproval],
    tool_call_id: str,
) -> PendingToolCallApproval:
    for pending_tool_call in pending_calls:
        if pending_tool_call.tool_call_id == tool_call_id:
            return PendingToolCallApproval(**pending_tool_call.model_dump())
    raise ValueError(f"Tool call is not part of the paused round: {tool_call_id}")


def validate_round_recovery_target(
    *,
    events: list[Event],
    pending_calls: list[PendingToolCallApproval],
    tool_call_id: str,
    input_id: str,
    tool_round_identity: ToolRoundIdentity,
    staged_terminals: list[tool_round_recovery.StagedToolCallTerminal] | None = None,
) -> None:
    # Round terminal events carry no approval_id (user-input rounds) and tool-call ids are not
    # unique across the session, so scope to the pause's resume window (matching
    # recorded_round_tool_outcomes) — a prior round reusing this id must not be seen here.
    pending_tool_call = round_tool_call_for_recovery(
        pending_calls=pending_calls,
        tool_call_id=tool_call_id,
    )
    if any(stage.tool_call_id == tool_call_id for stage in staged_terminals or ()):
        raise RuntimeError(
            "Tool call already has a staged terminal result. Retry the original user input."
        )
    identity = copy_tool_round_identity(tool_round_identity)
    state = resume_ledger.tool_call_recovery_state(
        events=user_input_resume_events(events, input_id),
        pending_calls=pending_calls,
        tool_call_id=pending_tool_call.tool_call_id,
        in_scope=lambda event: identity.matches_payload(event.payload),
        candidate_scope=lambda event: (
            identity.matches_payload(event.payload) or event.payload.get("input_id") == input_id
        ),
        terminal_event_types=_USER_INPUT_ROUND_TERMINAL_EVENT_TYPES,
    )

    if state.conflicting:
        return
    if state.terminal:
        raise RuntimeError(
            f"Tool call already has a terminal event and does not need recovery: {tool_call_id}"
        )
    if not state.started:
        raise RuntimeError(
            f"User input recovery requires a recorded tool.call.started event: {tool_call_id}"
        )


def _approval_tool_round_identity(approval: PendingToolApproval) -> ToolRoundIdentity:
    return ToolRoundIdentity(
        tool_round_id=approval.tool_round_id,
        model_step_id=approval.model_step_id,
        model_attempt_id=approval.model_attempt_id,
    )


def recovered_tool_result(
    *,
    request: ToolApprovalRecoveryRequest,
) -> ToolResult:
    if request.outcome not in {
        ToolApprovalRecoveryOutcome.COMPLETED,
        ToolApprovalRecoveryOutcome.FAILED,
    }:
        raise ValueError(f"Unsupported tool approval recovery outcome: {request.outcome}")
    return ToolResult(
        content=request.message,
        structured=request.structured,
        artifacts=request.artifacts,
        is_error=request.outcome == ToolApprovalRecoveryOutcome.FAILED,
    )


def pending_tool_call_approvals(
    *,
    tool_calls: list[runtime_records.ToolCallRequest],
    policy_outcomes: list[runtime_records.ToolCallPolicyOutcome] | None,
    default_policy_evidence: ToolPolicyEvidence = ToolPolicyEvidence.UNPLANNED,
    active_taint_by_id: Mapping[str, frozenset[str]] = MappingProxyType({}),
    redactor: SecretRedactor | None = None,
) -> list[PendingToolCallApproval]:
    policy_results_by_id: dict[str, ToolPolicyResult | None] = {}
    policy_evidence_by_id: dict[str, ToolPolicyEvidence] = {}
    if policy_outcomes is not None:
        policy_results_by_id = {outcome.call.id: outcome.result for outcome in policy_outcomes}
        policy_evidence_by_id = {outcome.call.id: outcome.evidence for outcome in policy_outcomes}
    pending_approvals: list[PendingToolCallApproval] = []
    for tool_call in tool_calls:
        policy_result = policy_results_by_id.get(tool_call.id)
        pending_approvals.append(
            PendingToolCallApproval(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=copy_durable_json_value(tool_call.arguments, "arguments"),
                arguments_state=tool_call.arguments_state,
                targeted_tool_grant_id=tool_call.targeted_tool_grant_id,
                model_tool_name=tool_call.model_tool_name,
                targeted_tool_invocation=tool_call.targeted_tool_invocation,
                targeted_tool_rejection=tool_call.targeted_tool_rejection,
                literal_redaction_marker=True if tool_call.literal_redaction_marker else None,
                policy_evidence=policy_evidence_by_id.get(
                    tool_call.id,
                    default_policy_evidence,
                ),
                policy_decision=policy_result.decision.value if policy_result is not None else None,
                command_denial_code=(
                    policy_result.command_denial_code if policy_result is not None else None
                ),
                reason=resume_ledger.policy_reason_for_pending_tool_call(
                    policy_result,
                    redactor=redactor,
                ),
                metadata=(
                    (
                        copy_durable_metadata(policy_result.metadata, "metadata")
                        if redactor is None
                        else copy_durable_json_value(
                            redactor.redact_json_values(policy_result.metadata),
                            "metadata",
                        )
                    )
                    if policy_result is not None
                    else {}
                ),
                active_taint_labels=sorted(active_taint_by_id.get(tool_call.id, frozenset())),
                planned_runs=(
                    tool_call.planned_runs
                    if policy_result is None
                    else policy_result._planned_runs or tool_call.planned_runs
                ),
            )
        )
    return pending_approvals


class ReviewedCalls(NamedTuple):
    """The calls of a round that a human review is about, and the arguments of exactly these."""

    calls: tuple[HumanReviewCall, ...]
    arguments_by_call: dict[str, dict[str, Any]]
    planned_arguments_by_call: dict[str, tuple[dict[str, Any], ...]]


def reviewed_calls(
    round_calls: Iterable[PendingToolCallApproval],
    *,
    revalidation: Any = None,
) -> ReviewedCalls:
    """What a review of a round shows its policy, while it waits and once it was decided."""

    settled = pending_approval_reader.settled_calls(round_calls)

    def _on_grant(call: PendingToolCallApproval):
        stored = pending_approval_reader.call_on_grant(call)
        return (
            stored if revalidation is None else revalidation.on_grant_for(call.tool_call_id, stored)
        )

    return ReviewedCalls(
        tuple(
            HumanReviewCall(
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                on_grant=_on_grant(call),
                planned_runs=tuple(
                    HumanReviewPlannedRun(tool_name=run.tool_name, place=run.place)
                    for run in call.planned_runs
                ),
            )
            for call in settled
        ),
        {
            call.tool_call_id: copy_json_value(call.arguments, "review arguments")
            for call in settled
        },
        {
            call.tool_call_id: tuple(
                copy_json_value(run.arguments, "review arguments") for run in call.planned_runs
            )
            for call in settled
            if call.planned_runs
        },
    )


def pending_round_tool_calls(
    approval: PendingToolApproval,
) -> list[PendingToolCallApproval]:
    return [PendingToolCallApproval(**call.model_dump()) for call in approval.tool_calls]


def tool_call_request_from_pending(
    call: PendingToolCallApproval,
    *,
    arguments: dict[str, Any] | None = None,
) -> runtime_records.ToolCallRequest:
    """Restore one private pending call without dropping gateway authority."""

    if type(call) is not PendingToolCallApproval:
        raise TypeError("call must be a PendingToolCallApproval.")
    return runtime_records.ToolCallRequest(
        id=call.tool_call_id,
        name=call.tool_name,
        arguments=copy_durable_json_value(
            call.arguments if arguments is None else arguments,
            "arguments",
        ),
        arguments_state=call.arguments_state if arguments is None else "finalized",
        targeted_tool_grant_id=call.targeted_tool_grant_id,
        model_tool_name=call.model_tool_name,
        targeted_tool_invocation=call.targeted_tool_invocation,
        targeted_tool_rejection=call.targeted_tool_rejection,
        # Replacement arguments come from the approver, not the proposal.
        literal_redaction_marker=call.literal_redaction_marker is True and arguments is None,
        planned_runs=call.planned_runs if arguments is None else (),
    )


def policy_result_from_pending_tool_call(
    pending_tool_call: PendingToolCallApproval,
) -> ToolPolicyResult | None:
    return resume_ledger.policy_result_from_pending_tool_call(pending_tool_call)


def _require_unstaged_approval_call(
    pending_round: pending_rounds.PendingToolRound, tool_call_id: str
) -> None:
    if any(staged.tool_call_id == tool_call_id for staged in pending_round.staged_terminals):
        raise RuntimeError(
            "Tool call already has a staged terminal result; "
            "retry the exact original approval request."
        )


def _checkpoint_with_legacy_approval_round(
    checkpoint: dict[str, Any] | None,
    *,
    approval: PendingToolApproval,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> dict[str, Any] | None:
    """Atomically upgrade an approval-only checkpoint at its exact claim."""

    pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
        checkpoint,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    if pending_round is not None:
        return checkpoint
    current_approval = pending_approval_reader.pending_approval_from_checkpoint(
        checkpoint,
        redactor=redactor,
    )
    if current_approval != approval:
        raise RuntimeError("Pending tool approval changed before legacy round migration.")
    copied = {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
    copied[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY] = (
        pending_approval_reader.planned_tool_round_from_pending_approval(approval).model_dump(
            mode="json"
        )
    )
    return copied


def _pending_approval_and_round_for_atomic_claim_from_owned(
    copied: dict[str, Any],
    *,
    approval_id: str,
    tool_round_id: str,
    gating_tool_call_id: str | None = None,
    recovery_tool_call_id: str | None = None,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> tuple[PendingToolApproval, pending_rounds.PendingToolRound]:
    if (gating_tool_call_id is None) == (recovery_tool_call_id is None):
        raise TypeError("Exactly one approval gating or recovery tool-call identity is required.")
    approval = pending_approval_reader._pending_approval_from_owned_checkpoint(
        None,
        copied,
        redactor=redactor,
    )
    if approval is None:
        raise RuntimeError("Session has no pending tool approval.")
    if approval.approval_id != approval_id or approval.tool_round_id != tool_round_id:
        raise ValueError("Tool approval identity does not match the current pending approval.")
    pending_round = pending_round_reader._pending_tool_round_from_owned_checkpoint(
        None,
        copied,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    reconstructed_approval_only_round = pending_round is None
    if reconstructed_approval_only_round:
        # Compatibility boundary for checkpoints written before the paired
        # approval/round contract. PendingToolApproval is itself validated and
        # carries the complete policy-planned call list; the atomic claim below
        # persists this projection before any resolution work can begin.
        pending_round = pending_approval_reader.planned_tool_round_from_pending_approval(approval)
    if pending_round.policy_state != "planned":
        raise RuntimeError("Pending tool approval has no durable policy plan.")
    if (
        pending_round.tool_round_id != approval.tool_round_id
        or pending_round.model_step_id != approval.model_step_id
        or pending_round.model_attempt_id != approval.model_attempt_id
        or (
            not reconstructed_approval_only_round
            and not pending_approval_reader.pending_approval_scope_matches_round(
                approval,
                pending_round,
            )
        )
        or [call.model_dump(mode="json") for call in pending_round.tool_calls]
        != [call.model_dump(mode="json") for call in approval.tool_calls]
    ):
        raise RuntimeError("Pending tool approval conflicts with its durable tool round.")
    gating_calls = [
        call for call in pending_round.tool_calls if call.tool_call_id == approval.tool_call_id
    ]
    gating_evidence = (
        None
        if len(gating_calls) != 1
        else pending_approval_reader.effective_tool_policy_evidence(gating_calls[0])
    )
    if len(gating_calls) != 1 or not (
        (
            gating_evidence is ToolPolicyEvidence.AUTHORITATIVE
            and gating_calls[0].policy_decision == ToolPolicyDecision.REQUIRE_APPROVAL.value
        )
        or gating_evidence is ToolPolicyEvidence.AMBIGUOUS
    ):
        raise RuntimeError(
            "Pending approval call is neither authoritatively approval-gated "
            "nor explicitly ambiguous."
        )
    resolution_intent = pending_approval_reader._approval_resolution_intent_from_owned_checkpoint(
        copied,
        redactor=redactor,
    )
    if resolution_intent is not None:
        require_resolution_intent_matches_approval(
            resolution_intent,
            approval=approval,
        )
    if gating_tool_call_id is not None and approval.tool_call_id != gating_tool_call_id:
        raise ValueError("Tool approval identity does not match the current pending approval.")
    if recovery_tool_call_id is not None and not any(
        call.tool_call_id == recovery_tool_call_id for call in pending_round.tool_calls
    ):
        raise ValueError("Recovery tool call is not part of the pending approval round.")
    return approval, pending_round


def _pending_approval_and_round_for_atomic_claim(
    checkpoint: dict[str, Any] | None,
    *,
    approval_id: str,
    tool_round_id: str,
    gating_tool_call_id: str | None = None,
    recovery_tool_call_id: str | None = None,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> tuple[PendingToolApproval, pending_rounds.PendingToolRound]:
    if (gating_tool_call_id is None) == (recovery_tool_call_id is None):
        raise TypeError("Exactly one approval gating or recovery tool-call identity is required.")
    if checkpoint is None:
        raise RuntimeError("Session has no pending tool approval.")
    copied = copy_durable_json_value(checkpoint, "checkpoint")
    return _pending_approval_and_round_for_atomic_claim_from_owned(
        copied,
        approval_id=approval_id,
        tool_round_id=tool_round_id,
        gating_tool_call_id=gating_tool_call_id,
        recovery_tool_call_id=recovery_tool_call_id,
        redactor=redactor,
        runtime_session=runtime_session,
    )


def _pending_approval_for_atomic_claim(
    checkpoint: dict[str, Any] | None,
    *,
    approval_id: str,
    tool_round_id: str,
    gating_tool_call_id: str | None = None,
    recovery_tool_call_id: str | None = None,
    redactor: SecretRedactor,
    runtime_session: Session | None = None,
) -> PendingToolApproval:
    approval, _pending_round = _pending_approval_and_round_for_atomic_claim(
        checkpoint,
        approval_id=approval_id,
        tool_round_id=tool_round_id,
        gating_tool_call_id=gating_tool_call_id,
        recovery_tool_call_id=recovery_tool_call_id,
        redactor=redactor,
        runtime_session=runtime_session,
    )
    return approval
