"""Read saved approvals and interpret their pending-action evidence."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_value,
    require_durable_clean_nonblank,
)
from cayu.approvals.tools import (
    PendingToolApproval,
    PendingToolCallApproval,
    ToolApprovalDecision,
    ToolPolicyEvidence,
)
from cayu.execution_units import ToolRoundIdentity
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions._checkpoint_secret_validation import durable_value_contains_secret
from cayu.sessions.pending_action_contracts import PendingApprovalCall, PendingApprovalRun
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.approvals.user_input import PendingUserInput

PENDING_TOOL_APPROVAL_CHECKPOINT_KEY = "pending_tool_approval"
APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY = "approval_resolution_intent"
# The redacted request of that decision, for finishing it after its process was lost. It is
# outside the intent because a release that doesn't know it refuses a changed intent.
APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY = "approval_resolution_request"
# Names the approval that a process began to finish by itself, in the claim, before anything of
# the round runs. So a call that kills its process is tried once and not at every start. It is
# outside the request because a release that doesn't know it refuses a changed request.
APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY = "approval_automatic_attempt"


def tool_round_secret_resolution_scope(
    pending_round: pending_rounds.PendingToolRound,
) -> Literal["static", "dynamic", "unknown"]:
    """Return positive durable secret-scope evidence for one tool round."""

    if type(pending_round) is not pending_rounds.PendingToolRound:
        raise TypeError("pending_round must be a PendingToolRound.")
    publication = pending_round.assistant_publication
    return "unknown" if publication is None else publication.secret_resolution_scope


def pending_approval_scope_matches_round(
    approval: PendingToolApproval,
    pending_round: pending_rounds.PendingToolRound,
) -> bool:
    """Accept legacy unknown scope, otherwise require paired positive evidence."""

    if type(approval) is not PendingToolApproval:
        raise TypeError("approval must be a PendingToolApproval.")
    round_scope = tool_round_secret_resolution_scope(pending_round)
    return (
        approval.secret_resolution_scope == "unknown"
        or approval.secret_resolution_scope == round_scope
    )


def public_pending_approval_reason(
    approval: PendingToolApproval,
    *,
    tool_call_id: str | None = None,
) -> str | None:
    """Return policy reason only with positive static-scope evidence."""

    if type(approval) is not PendingToolApproval:
        raise TypeError("approval must be a PendingToolApproval.")
    if approval.publish_arguments is not True or approval.secret_resolution_scope != "static":
        return None
    if tool_call_id is None or tool_call_id == approval.tool_call_id:
        return approval.reason
    for call in approval.tool_calls:
        if call.tool_call_id == tool_call_id:
            return call.reason
    return None


def planned_tool_round_from_pending_approval(
    approval: PendingToolApproval,
) -> pending_rounds.PendingToolRound:
    """Project the complete planned round carried by an approval checkpoint.

    Releases before the paired-checkpoint contract stored the approval as the
    only round authority. The approval already contains every call and its
    policy decision, so it is sufficient positive evidence to reconstruct the
    missing round during an atomic claim without re-running policy.
    """

    if type(approval) is not PendingToolApproval:
        raise TypeError("Pending approval must be a PendingToolApproval.")
    return pending_rounds.PendingToolRound(
        tool_round_id=approval.tool_round_id,
        model_step_id=approval.model_step_id,
        model_attempt_id=approval.model_attempt_id,
        agent_name=approval.agent_name,
        environment_name=approval.environment_name,
        task_id=approval.task_id,
        execution_profile_fingerprint=approval.execution_profile_fingerprint,
        tool_calls=approval.tool_calls,
        policy_state="planned",
        policy_context_version=1,
        structured_output=approval.structured_output,
        thinking=approval.thinking,
        max_steps=approval.max_steps,
        max_steps_unbounded=approval.max_steps_unbounded,
        limits=approval.limits,
        run_limit_accounting=approval.run_limit_accounting,
        budget_limits=approval.budget_limits,
        retry_policy=approval.retry_policy,
    )


def pending_approval_from_checkpoint(
    checkpoint: dict[str, Any] | None,
    *,
    redactor: SecretRedactor | None = None,
    consume_on_rejection: bool = False,
) -> PendingToolApproval | None:
    if type(consume_on_rejection) is not bool:
        raise TypeError("consume_on_rejection must be a bool.")
    if checkpoint is None:
        return None
    copied_checkpoint = copy_durable_json_value(checkpoint, "checkpoint")
    try:
        return _pending_approval_from_owned_checkpoint(
            checkpoint,
            copied_checkpoint,
            redactor=redactor,
            consume_on_rejection=consume_on_rejection,
        )
    finally:
        # The inner parser clears rejected private data. Do not retain the
        # caller-owned source in this wrapper's exception traceback.
        checkpoint = None
        copied_checkpoint = None


def _pending_approval_from_owned_checkpoint(
    checkpoint: dict[str, Any] | None,
    copied_checkpoint: dict[str, Any],
    *,
    redactor: SecretRedactor | None = None,
    consume_on_rejection: bool = False,
) -> PendingToolApproval | None:
    """Parse an immediately owned, validated snapshot; never retain or cache it."""
    value = copied_checkpoint.get(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
    if value is None:
        return None
    if redactor is not None and durable_value_contains_secret(
        value,
        redactor=redactor,
        path=(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,),
    ):
        # Public callers retain their input by default. Runtime callers opt in
        # to consuming their private checkpoint copy so no outer traceback
        # frame keeps executable secret-bearing state.
        if type(value) is dict:
            value.clear()
        value = None
        copied_checkpoint.clear()
        if consume_on_rejection and checkpoint is not None:
            checkpoint.clear()
        checkpoint = None
        raise ValueError(
            "Pending tool approval checkpoint contains a workload secret and cannot be executed."
        ) from None
    if type(value) is not dict:
        raise ValueError("Pending tool approval checkpoint must be an object.")
    validation_rejected = False
    try:
        approval = PendingToolApproval(**value)
    except Exception:
        if redactor is None:
            raise
        validation_rejected = True
    if validation_rejected:
        value.clear()
        value = None
        copied_checkpoint.clear()
        if consume_on_rejection and checkpoint is not None:
            checkpoint.clear()
        checkpoint = None
        raise ValueError(
            "Pending tool approval checkpoint is invalid and cannot be executed."
        ) from None
    # The approval's own arguments are its gating call's, so the calls cover them.
    if any(call.arguments_redacted for call in approval.tool_calls):
        raise ValueError(
            "Pending approval arguments contain a redaction marker and cannot be executed."
        )
    return approval


def effective_tool_policy_evidence(
    pending_tool_call: PendingToolCallApproval,
) -> ToolPolicyEvidence:
    """Return explicit evidence, conservatively classifying legacy records.

    A legacy recognized decision is authoritative because it is durable.
    Absence of a decision in an old paused checkpoint is never positive
    authorization; it represents a call that was unregistered when planned.
    Raw legacy rounds are separately promoted to ``AMBIGUOUS`` by recovery.
    """

    if pending_tool_call.policy_evidence is not None:
        return pending_tool_call.policy_evidence
    if pending_tool_call.policy_decision in {
        ToolPolicyDecision.ALLOW.value,
        ToolPolicyDecision.DENY.value,
        ToolPolicyDecision.REQUIRE_APPROVAL.value,
    }:
        return ToolPolicyEvidence.AUTHORITATIVE
    return ToolPolicyEvidence.UNREGISTERED


def call_on_grant(call: PendingToolCallApproval) -> Literal["eligible", "denied", "withheld"]:
    """What approving the round does with ``call``: run it, leave it denied by the policy, or
    withhold it, when no authoritative decision allows it (an unknown tool, for example)."""

    if effective_tool_policy_evidence(call) is not ToolPolicyEvidence.AUTHORITATIVE:
        return "withheld"
    if call.policy_decision == ToolPolicyDecision.DENY.value:
        return "denied"
    if call.policy_decision in {
        ToolPolicyDecision.ALLOW.value,
        ToolPolicyDecision.REQUIRE_APPROVAL.value,
    }:
        return "eligible"
    return "withheld"


def call_is_held(call: PendingToolCallApproval) -> bool:
    """Whether ``call`` waits for an approval of its own.

    It is planned as a denial, but nobody refused it.
    """

    return (
        call.policy_decision == ToolPolicyDecision.DENY.value
        and type(call.metadata.get(HELD_TOOL_CALL_KEY)) is str
    )


def settled_calls(
    round_calls: Iterable[PendingToolCallApproval],
) -> tuple[PendingToolCallApproval, ...]:
    """The calls of a round that an approval, a denial or an answer in it settles.

    That is all but the held ones, which a decision about the round leaves alone. Whatever a
    person is shown of a round, its names, arguments, reasons or counts, is read from these.
    What binds, carries out or recovers a round reads every call.
    """

    return tuple(call for call in round_calls if not call_is_held(call))


def _planned_runs(
    call: PendingToolCallApproval,
    on_grant: Literal["eligible", "denied", "withheld"],
    *,
    reasons: bool,
) -> tuple[PendingApprovalRun, ...]:
    if on_grant != "eligible":
        return ()
    return tuple(
        PendingApprovalRun(
            tool_name=run.tool_name,
            place=run.place,
            needs_approval=run.needs_approval,
            reason=run.reason if reasons else None,
        )
        for run in call.planned_runs
    )


def approval_calls(approval: PendingToolApproval) -> tuple[PendingApprovalCall, ...]:
    """Every call one decision on ``approval`` settles, in the model's order.

    A withheld call has no name: it may be one the model made up. A reason is public under
    the rule for the approval's own (``public_pending_approval_reason``).
    """

    calls = []
    public = approval.publish_arguments is True and approval.secret_resolution_scope == "static"
    for call in settled_calls(approval.tool_calls):
        on_grant = call_on_grant(call)
        withheld = on_grant == "withheld"
        calls.append(
            PendingApprovalCall(
                tool_name=None if withheld else call.tool_name,
                on_grant=on_grant,
                reason=None
                if withheld
                else public_pending_approval_reason(approval, tool_call_id=call.tool_call_id),
                planned_runs=_planned_runs(call, on_grant, reasons=public),
            )
        )
    return tuple(calls)


def question_calls(question: PendingUserInput) -> tuple[PendingApprovalCall, ...]:
    """Every call that goes on when ``question`` is answered, in the model's order.

    The call that asks is one of them. No reason is given: a question keeps its own secret
    scope, and the rule for an approval's reasons doesn't cover it.
    """

    calls = []
    for call in settled_calls(question.tool_calls):
        on_grant = call_on_grant(call)
        name = None if on_grant == "withheld" else call.tool_name
        runs = _planned_runs(call, on_grant, reasons=False)
        calls.append(PendingApprovalCall(tool_name=name, on_grant=on_grant, planned_runs=runs))
    return tuple(calls)


def tool_policy_plan_refused(
    policy_result: ToolPolicyResult | None, policy_evidence: ToolPolicyEvidence | None
) -> bool:
    """Whether a planned decision refused its call: non-authoritative evidence, or DENY.

    No plan at all (``None`` for both) is not a refusal: the call is decided
    where it runs.
    """

    if policy_evidence is not None and policy_evidence is not ToolPolicyEvidence.AUTHORITATIVE:
        return True
    return policy_result is not None and policy_result.decision is ToolPolicyDecision.DENY


def tool_call_plan_refused(pending_tool_call: PendingToolCallApproval) -> bool:
    """Whether the round's durable plan already refused this call.

    Refused: unexposed, unregistered or ambiguous when planned, or planned
    DENY. Such a call is never run and never answered by anything else: every
    path leaves it to its own rejection, so a crash can't change its answer.
    """

    evidence = effective_tool_policy_evidence(pending_tool_call)
    return (
        evidence is not ToolPolicyEvidence.AUTHORITATIVE
        or pending_tool_call.policy_decision == ToolPolicyDecision.DENY.value
    )


def approved_arguments_sha256(arguments: dict[str, Any]) -> str:
    """Bind approved arguments by their canonical durable JSON bytes."""

    return sha256(canonical_durable_json_bytes(arguments, "approved_arguments")).hexdigest()


class ApprovedToolArguments(BaseModel):
    """Changed arguments accepted for the gating call before it was claimed.

    Admission re-authorized them at request time; resume runs them under the
    approval's own decision and never re-runs policy, so no policy result is kept.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    arguments: dict[str, Any] = Field(repr=False)
    arguments_sha256: str

    @field_validator("arguments", mode="before")
    @classmethod
    def copy_arguments(cls, value: Any) -> dict[str, Any]:
        copied = copy_durable_json_value(value, "approved_arguments")
        if type(copied) is not dict:
            raise ValueError("approved_arguments must be an object.")
        return copied

    @model_validator(mode="after")
    def validate_digest(self) -> ApprovedToolArguments:
        if self.arguments_sha256 != approved_arguments_sha256(self.arguments):
            raise ValueError("approved_arguments_sha256 does not match approved_arguments.")
        return self


class ApprovalResolutionIntent(BaseModel):
    """Immutable resolution authority retained with one pending approval."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    approval_id: str
    tool_call_id: str
    tool_round_id: str
    model_step_id: str
    model_attempt_id: str
    decision: ToolApprovalDecision
    pause_resolved_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)
    # ``None`` loads checkpoints written before request digests existed. It is
    # intentionally non-authoritative and must never be upgraded after the fact.
    resolution_request_digest: str | None = None
    # Reviewed tool arguments remain immutable even as the paired round's
    # publication coverage advances. Legacy/unreviewed claims do not acquire
    # this authority retroactively.
    reviewed_approval_digest: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Written in the same claim as the decision, before any dispatch.
    approved_arguments: ApprovedToolArguments | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("pause_resolved_at")
    @classmethod
    def validate_pause_resolved_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("pause_resolved_at must be timezone-aware.")
        return value.astimezone(UTC)

    @field_validator("approval_id", "tool_call_id")
    @classmethod
    def validate_nonblank_identity(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("resolution_request_digest", "reviewed_approval_digest")
    @classmethod
    def validate_resolution_request_digest(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if (
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("resolution_request_digest must be a lowercase SHA-256 digest.")
        return value

    @model_validator(mode="after")
    def validate_execution_identity(self) -> ApprovalResolutionIntent:
        if (
            self.approved_arguments is not None
            and self.decision is not ToolApprovalDecision.APPROVE
        ):
            raise ValueError("Approved arguments require an approval decision.")
        ToolRoundIdentity(
            tool_round_id=self.tool_round_id,
            model_step_id=self.model_step_id,
            model_attempt_id=self.model_attempt_id,
        )
        return self


def approval_resolution_intent_from_checkpoint(
    checkpoint: dict[str, Any] | None,
    *,
    redactor: SecretRedactor | None = None,
) -> ApprovalResolutionIntent | None:
    if checkpoint is None:
        return None
    copied = copy_durable_json_value(checkpoint, "checkpoint")
    return _approval_resolution_intent_from_owned_checkpoint(copied, redactor=redactor)


def _approval_resolution_intent_from_owned_checkpoint(
    copied_checkpoint: dict[str, Any],
    *,
    redactor: SecretRedactor | None = None,
) -> ApprovalResolutionIntent | None:
    """Parse an immediately owned, validated snapshot; never retain or cache it."""
    value = copied_checkpoint.get(APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY)
    if value is None:
        return None
    if redactor is not None and durable_value_contains_secret(
        value,
        redactor=redactor,
        path=(APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,),
    ):
        raise ValueError(
            "Approval resolution intent contains a workload secret and cannot be executed."
        )
    if type(value) is not dict:
        raise ValueError("Approval resolution intent checkpoint must be an object.")
    try:
        return ApprovalResolutionIntent.model_validate(value)
    except Exception:
        if redactor is None:
            raise
        raise ValueError(
            "Approval resolution intent checkpoint is invalid and cannot be executed."
        ) from None
