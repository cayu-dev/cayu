"""Requests that decide a waiting tool call, and the records of one that waits.

A waiting call and its exact arguments are kept in its session's checkpoint, and the
decision in the session too, so both survive a restart when the session store is durable.
``ToolApprovalRequest`` says how to read a decision back and what an application may still
have to keep.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema  # noqa: TC002 - Pydantic needs this at runtime.

from cayu._command_diagnostics import CommandDenialCode
from cayu._validation import (
    copy_durable_json_object,
    copy_durable_json_value,
    copy_durable_metadata,
    json_utf8_size_within_limit,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.approvals.actors import EXPIRY_RESOLUTION_ACTOR_SUBJECT as EXPIRY_RESOLUTION_ACTOR_SUBJECT
from cayu.approvals.actors import (
    RESOLUTION_ACTOR_RESERVED_SUBJECT_PREFIX as RESOLUTION_ACTOR_RESERVED_SUBJECT_PREFIX,
)
from cayu.approvals.actors import ResolutionActor as ResolutionActor
from cayu.approvals.actors import ResolutionActorSource as ResolutionActorSource
from cayu.approvals.actors import copy_resolution_actor as copy_resolution_actor
from cayu.approvals.actors import expiry_resolution_actor as expiry_resolution_actor
from cayu.approvals.actors import resolution_actor_payload as resolution_actor_payload
from cayu.approvals.authorization_grants import (
    TOOL_AUTHORIZATION_GRANT_METADATA_KEY,
    TOOL_AUTHORIZATION_GRANT_OFFER_METADATA_KEY,
)
from cayu.approvals.review import HumanReviewReference
from cayu.approvals.revisions import validate_approval_revision_metadata
from cayu.budgets._run_limit_accounting import (
    RunLimitAccountingContext,
    has_run_limit_accounting_authority,
)
from cayu.budgets.base import BudgetLimit, copy_budget_limits, copy_request_budget_limits
from cayu.budgets.run_limits import RunLimits, copy_run_limits
from cayu.configuration import MAX_STEPS
from cayu.context.structured_output import StructuredOutputSpec, copy_structured_output_spec
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import ExecutionDeadline
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    copy_execution_profile_adoption_intent,
)
from cayu.execution_units import ToolRoundIdentity
from cayu.providers.retry_policy import RetryPolicy, copy_retry_policy
from cayu.runtime.loop_policies import LoopPolicy, validate_loop_policies
from cayu.tools._argument_publication import pause_checkpoint_validation_view
from cayu.tools._policy_evidence import ToolPolicyEvidence
from cayu.tools.grants import (
    TARGETED_TOOL_DIGEST_PATTERN,
    TARGETED_TOOL_TRANSCRIPT_REFERENCE,
    RejectedTargetedToolInvocation,
    ResolvedTargetedToolInvocation,
)
from cayu.vaults.redaction import contains_redacted_secret


class ToolApprovalDecision(StrEnum):
    APPROVE = "approve"
    DENY = "deny"


class ToolApprovalDecisionConflict(ValueError):
    """A different decision was stored before the first tool could start."""

    def __init__(self, decision: ToolApprovalDecision) -> None:
        self.stored_decision = decision
        super().__init__(
            f"This approval already has a stored decision ({decision.value}). "
            "Retry the original request or finish the stored approval."
        )


class ToolApprovalRecoveryOutcome(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


# Approved arguments share the HTTP control-plane bound for caller-supplied JSON.
MAX_APPROVED_TOOL_ARGUMENTS_BYTES = 64 * 1024


class ToolApprovalArgumentsRefused(ValueError):
    """Changed arguments were refused before the approval was claimed.

    The approval stays pending and no tool ran; resolve it again with an
    accepted edit, without arguments, or with a denial.
    """


class ToolApprovalFinishRefusal(StrEnum):
    """Why ``CayuApp.finish_tool_approval`` didn't finish a decided approval."""

    REQUEST_NOT_STORED = "request_not_stored"
    REQUEST_HELD_SECRET = "request_held_secret"
    LOOP_POLICIES_REQUIRED = "loop_policies_required"
    NOT_STOPPED_BY_RECOVERY = "not_stopped_by_recovery"
    ALREADY_STARTED = "already_started"
    EXPIRED = "expired"


class ToolApprovalFinishRefused(RuntimeError):
    """A decided approval was left as it was; ``refusal`` says why.

    No tool ran and the decision is still stored. The message says what to do.
    """

    def __init__(self, refusal: ToolApprovalFinishRefusal, message: str) -> None:
        super().__init__(message)
        self.refusal = refusal


class ToolApprovalProfileAdoptionRefused(ValueError):
    """A pending approval can't move to the application's changed execution profile.

    Raised before the approval is claimed, with the approval still pending and
    no tool run by this decision; calls of the round that finished before it
    stay done, and the session records them. Either a paused call no longer passes the current tool and tool
    policy the same way (deny it so the agent can propose the call again), a
    denial came after another decision was recorded (end the session with
    ``CayuApp.close_session``), or
    the agent's tools were added, removed or redescribed since the call was
    proposed (settle it with the application version that proposed it).
    """


class ToolApprovalRequest(BaseModel):
    """Caller decision for a pending tool approval.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default
    to ``None``, which means "inherit the original run's configuration" as
    persisted on the pending approval checkpoint. An explicit value is accepted
    only when it preserves the invocation's frozen execution profile.
    ``execution_deadline`` gives the session a new execution deadline, admitted
    like a new run's, before it continues; ``None`` keeps the stored one. A
    top-level session whose deadline was the default for runs started inside a
    task handler gets back the time it had left when it paused without it.

    ``profile_adoption`` lets the decision settle after the application's
    execution profile changed while the approval was pending, for example after
    a Cayu upgrade. The configured ``ExecutionProfilePolicy`` decides, as it does
    for ``ResumeRequest.profile_adoption``; a change to the Cayu runtime alone is
    adopted without it when no policy is configured. Either way the paused calls
    are first checked again against the current tools and tool policy, and the
    approval still covers only the exact call and arguments it was requested for.
    An adoption is kept with its ``reason``, actor and policy in the session's
    ``session.execution_profile.decided`` event, so it needs no record of your own.

    What Cayu keeps: the exact arguments of the waiting call until it settles, with edited
    ``arguments`` stored beside them before the tool runs; and the decision and
    ``resolved_by`` (without ``claims``) in the session's events until the session is
    deleted. ``CayuApp.read_tool_call_proposal`` returns who decided a proposed call and
    when; for any call, read its ``tool.call.approved`` or ``tool.call.approval_denied``
    event with ``app.session_store.load_events``. So don't copy the call or the decision
    into a table so that a restart can replay it. A copy is right when the decision has to
    outlive its session (``cayu guide long-running``, "Keep an outcome after its session").

    The event has the ``reason`` and bounded ``metadata``, also when the environment has a
    vault. What the application's ``secret_redactor`` recognizes is redacted there. A
    vault's value isn't recognized, even if a tool of the same session has used it, so
    don't put a secret into either: it would stay in the event.

    What it may not keep: the arguments can be missing after the call settled (see
    ``ToolCallProposalOutcome``). ``CayuApp.inspect_decided_approval`` still shows the
    proposed ones that your human review policy names. With a vault, the policy must also
    attest that they are safe to show.

    Sending an equal request again after the call settled runs nothing, and a different
    one is refused. The limit: when work stops after the decision is stored but
    before the tool starts, an equal request (decision, ``arguments``, ``reason``,
    ``metadata``, ``resolved_by`` with its claims, ``review_reference``) finishes the call,
    and so does ``CayuApp.finish_tool_approval`` when it was the process that was lost.
    Cayu keeps a redacted copy of the request for that, without the claims, until the
    approval closes. Where it refuses, only an equal request finishes the call: keep yours
    until ``resolve_tool_approval`` yields a ``session.checkpointed`` event with ``cleared``
    true if that matters (metadata with a secret in it, or a stream you may close early).
    """

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )

    review_reference: HumanReviewReference | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )
    session_id: str
    task_worker_id: str | None = None
    task_handoff_id: str | None = None
    approval_id: str
    tool_round_id: str
    tool_call_id: str
    decision: ToolApprovalDecision
    # Replacement arguments for the gating call only, approved with changes.
    arguments: dict[str, Any] | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    # A new execution deadline for the session, admitted before it continues. It
    # replaces the stored one; ``None`` keeps it (see ``ExecutionDeadlineReport``).
    execution_deadline: ExecutionDeadline | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    # Adopt the current execution profile if it changed while the approval was pending.
    profile_adoption: ExecutionProfileAdoptionIntent | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    loop_policies: SkipJsonSchema[tuple[LoopPolicy, ...]] = Field(
        default_factory=tuple,
        exclude=True,
    )
    # The grant marker the grant service issued on this exact request object.
    # In-process provenance only: a serialized or rebuilt request never has it.
    _issued_authorization_grant: dict[str, Any] | None = PrivateAttr(default=None)
    # Set by a route whose caller may not see everything: whether part of the kept
    # knowledge the call rests on, as just read, was withheld from that caller. ``None``
    # for a caller who sees all of it, or no caller. In-process only, as above.
    _knowledge_withheld: Callable[[Any], Awaitable[bool]] | None = PrivateAttr(default=None)
    # Set when the caller sent what their card showed of that knowledge: whether their card
    # would still show it. ``None`` when they sent nothing. In-process only.
    _knowledge_as_seen: Callable[[], Awaitable[bool]] | None = PrivateAttr(default=None)

    @field_validator("session_id", "approval_id", "tool_round_id", "tool_call_id")
    @classmethod
    def validate_nonblank_ids(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("arguments", mode="before")
    @classmethod
    def copy_arguments(cls, value: Any) -> dict[str, Any] | None:
        return copy_approved_tool_arguments(value)

    @model_validator(mode="after")
    def validate_approved_arguments(self) -> ToolApprovalRequest:
        if self.arguments is not None and self.decision is not ToolApprovalDecision.APPROVE:
            raise ValueError("Approved arguments require decision=approve.")
        if self.arguments is not None and self.review_reference is not None:
            # The reviewed content binding names the model's proposal; an edit
            # would execute content the review never covered.
            raise ValueError("Approval cannot change the arguments of a human-reviewed proposal.")
        return self

    @field_validator("profile_adoption", mode="before")
    @classmethod
    def copy_profile_adoption(cls, value: object) -> ExecutionProfileAdoptionIntent | None:
        if value is None:
            return None
        if isinstance(value, ExecutionProfileAdoptionIntent):
            return copy_execution_profile_adoption_intent(value)
        return ExecutionProfileAdoptionIntent.model_validate(value)

    @field_validator("task_worker_id", "task_handoff_id")
    @classmethod
    def validate_task_worker_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "task continuation authority")

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ToolApprovalRequest:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self

    @model_validator(mode="after")
    def validate_approval_revision(self) -> ToolApprovalRequest:
        # A declared revision names what was approved, so it must be well formed
        # and accompany an approval; it never carries the revised content.
        if (
            validate_approval_revision_metadata(self.metadata) is not None
            and self.decision is not ToolApprovalDecision.APPROVE
        ):
            raise ValueError("An approval revision requires decision=approve.")
        return self

    @field_validator("reason")
    @classmethod
    def validate_optional_reason(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_durable_nonblank(value, info.field_name)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value)

    @field_validator("resolved_by")
    @classmethod
    def copy_resolved_by(cls, value: ResolutionActor | None) -> ResolutionActor | None:
        return copy_resolution_actor(value)

    @field_validator("structured_output")
    @classmethod
    def copy_structured_output(
        cls,
        value: StructuredOutputSpec | None,
    ) -> StructuredOutputSpec | None:
        return copy_structured_output_spec(value)

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits | None) -> RunLimits | None:
        if value is None:
            return None
        return copy_run_limits(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @field_validator("loop_policies", mode="before")
    @classmethod
    def copy_loop_policies(cls, value) -> tuple[LoopPolicy, ...]:
        return validate_loop_policies(value, field_name="loop_policies")


class ToolApprovalRecoveryRequest(BaseModel):
    """Caller-supplied terminal outcome for an approved tool with unknown result.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` default
    to ``None``, which means "inherit the original run's configuration" as
    persisted on the pending approval checkpoint. An explicit value is accepted
    only when it preserves the invocation's frozen execution profile.
    """

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )

    review_reference: HumanReviewReference | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )
    session_id: str
    task_worker_id: str | None = None
    task_handoff_id: str | None = None
    approval_id: str
    tool_round_id: str
    tool_call_id: str
    outcome: ToolApprovalRecoveryOutcome
    message: str
    structured: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    resolved_by: ResolutionActor | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    loop_policies: SkipJsonSchema[tuple[LoopPolicy, ...]] = Field(
        default_factory=tuple,
        exclude=True,
    )

    @field_validator("session_id", "approval_id", "tool_round_id", "tool_call_id")
    @classmethod
    def validate_nonblank_ids(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("task_worker_id", "task_handoff_id")
    @classmethod
    def validate_task_worker_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "task continuation authority")

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ToolApprovalRecoveryRequest:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str, info) -> str:
        return require_durable_nonblank(value, info.field_name)

    @field_validator("reason")
    @classmethod
    def validate_optional_reason(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_durable_nonblank(value, info.field_name)

    @field_validator("structured", "artifacts", "metadata", mode="before")
    @classmethod
    def copy_json_fields(cls, value, info):
        if info.field_name == "metadata":
            return copy_durable_metadata(value)
        return copy_durable_json_value(value, info.field_name)

    @field_validator("resolved_by")
    @classmethod
    def copy_resolved_by(cls, value: ResolutionActor | None) -> ResolutionActor | None:
        return copy_resolution_actor(value)

    @field_validator("structured_output")
    @classmethod
    def copy_structured_output(
        cls,
        value: StructuredOutputSpec | None,
    ) -> StructuredOutputSpec | None:
        return copy_structured_output_spec(value)

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits | None) -> RunLimits | None:
        if value is None:
            return None
        return copy_run_limits(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_request_budget_limits(value)

    @field_validator("loop_policies", mode="before")
    @classmethod
    def copy_loop_policies(cls, value) -> tuple[LoopPolicy, ...]:
        return validate_loop_policies(value, field_name="loop_policies")


class PendingPlannedToolRun(BaseModel):
    """A run that a waiting call will make in another place, as its tool planned it.

    Approving the call covers this run once, for exactly this tool, these arguments, this
    place and key, and while no taint label beyond ``taint_labels`` is active.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    place: str
    key: str
    needs_approval: StrictBool
    reason: str | None = None
    taint_labels: list[str] = Field(default_factory=list)

    @field_validator("tool_name", "place", "key")
    @classmethod
    def validate_names(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("arguments", mode="before")
    @classmethod
    def copy_arguments(cls, value: Any) -> Any:
        return copy_durable_json_value(value, "arguments")


class PendingToolCallApproval(BaseModel):
    """One tool call captured inside a pending approval round."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_state: Literal["finalized", "unavailable"] = Field(
        default="finalized",
        exclude_if=lambda value: value == "finalized",
    )
    targeted_tool_grant_id: str | None = Field(
        default=None,
        pattern=TARGETED_TOOL_DIGEST_PATTERN,
        exclude_if=lambda value: value is None,
    )
    model_tool_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    targeted_tool_invocation: ResolvedTargetedToolInvocation | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    targeted_tool_rejection: RejectedTargetedToolInvocation | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    # Set only when the runtime raised this call exactly as application code
    # proposed it, so the redaction marker in its arguments is quoted text, not
    # a redacted secret. Model-raised calls never carry it: a model can echo a
    # marker it saw in place of a secret.
    literal_redaction_marker: Literal[True] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    # ``None`` is accepted only as a legacy representation. Callers must use
    # ``effective_tool_policy_evidence`` before making an authority decision.
    policy_evidence: ToolPolicyEvidence | None = None
    policy_decision: str | None = None
    command_denial_code: CommandDenialCode | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Taint labels active for this call when the round paused, so the resumed tool sees the same
    # taint the policy gated it with (a run-request seed would otherwise not survive the checkpoint).
    active_taint_labels: list[str] = Field(default_factory=list)
    # What the tool will run in other places. The person approves it with the call, and any
    # change of it changes the approval's digest.
    planned_runs: tuple[PendingPlannedToolRun, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @field_validator("tool_call_id", "tool_name")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("model_tool_name")
    @classmethod
    def validate_model_tool_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "model_tool_name")

    @field_validator("targeted_tool_invocation", mode="before")
    @classmethod
    def copy_targeted_tool_invocation(cls, value: object) -> object:
        if isinstance(value, ResolvedTargetedToolInvocation):
            return value.model_dump(mode="python")
        return value

    @field_validator("targeted_tool_rejection", mode="before")
    @classmethod
    def copy_targeted_tool_rejection(cls, value: object) -> object:
        if isinstance(value, RejectedTargetedToolInvocation):
            return value.model_dump(mode="python")
        return value

    @field_validator("active_taint_labels", mode="before")
    @classmethod
    def validate_active_taint_labels(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise TypeError("active_taint_labels must be a list of strings.")
        return [require_durable_clean_nonblank(item, "active_taint_labels") for item in value]

    @field_validator("policy_decision", "reason")
    @classmethod
    def validate_optional_nonblank_fields(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        if info.field_name == "reason":
            return require_durable_nonblank(value, info.field_name)
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("arguments", "metadata", mode="before")
    @classmethod
    def copy_json_fields(cls, value: dict[str, Any], info) -> dict[str, Any]:
        if info.field_name == "metadata":
            return copy_durable_metadata(value)
        return copy_durable_json_value(value, info.field_name)

    @model_validator(mode="after")
    def validate_policy_evidence(self) -> PendingToolCallApproval:
        if self.arguments_state == "unavailable" and self.arguments:
            raise ValueError("Unavailable pending tool-call arguments must be empty.")
        recognized_decisions = {
            "allow",
            "deny",
            "require_approval",
        }
        if (
            self.policy_evidence is ToolPolicyEvidence.AUTHORITATIVE
            and self.policy_decision not in recognized_decisions
        ):
            raise ValueError("Authoritative tool-policy evidence requires a recognized decision.")
        if (
            self.policy_evidence
            in {
                ToolPolicyEvidence.UNPLANNED,
                ToolPolicyEvidence.UNREGISTERED,
                ToolPolicyEvidence.UNEXPOSED,
                ToolPolicyEvidence.AMBIGUOUS,
            }
            and self.policy_decision is not None
        ):
            raise ValueError(
                "Non-authoritative tool-policy evidence cannot carry a policy decision."
            )
        if self.targeted_tool_invocation is not None and self.targeted_tool_rejection is not None:
            raise ValueError("A pending call cannot be both targeted-resolved and rejected.")
        if self.targeted_tool_invocation is not None:
            invocation = self.targeted_tool_invocation
            if (
                self.model_tool_name != invocation.model_tool_name
                or self.tool_name != invocation.effective_tool_name
                or self.tool_call_id != invocation.outer_tool_call_id
            ):
                raise ValueError("Pending targeted invocation conflicts with its effective call.")
            if (
                self.targeted_tool_grant_id is not None
                and self.targeted_tool_grant_id != invocation.grant_id
            ):
                raise ValueError("Pending grant selection conflicts with its targeted invocation.")
        if self.targeted_tool_rejection is not None:
            rejection = self.targeted_tool_rejection
            if (
                self.model_tool_name != rejection.model_tool_name
                or self.tool_name != rejection.model_tool_name
            ):
                raise ValueError("Pending targeted rejection conflicts with its model call.")
        if self.model_tool_name is not None and (
            self.targeted_tool_invocation is None and self.targeted_tool_rejection is None
        ):
            raise ValueError("Pending model tool alias requires targeted-tool evidence.")
        if self.literal_redaction_marker is True and not contains_redacted_secret(self.arguments):
            raise ValueError("A literal redaction marker requires arguments that quote it.")
        return self

    @property
    def arguments_redacted(self) -> bool:
        """Whether the arguments hold a redaction marker that may stand for a secret."""

        return (
            self.literal_redaction_marker is None and contains_redacted_secret(self.arguments)
        ) or any(contains_redacted_secret(run.arguments) for run in self.planned_runs)

    @property
    def transcript_arguments(self) -> dict[str, Any]:
        """Return the non-authoritative provider-history argument projection."""

        if self.targeted_tool_invocation is not None:
            if self.targeted_tool_invocation.dispatch_kind == "native":
                return copy_durable_json_value(self.arguments, "arguments")
            return {
                "tool_ref": TARGETED_TOOL_TRANSCRIPT_REFERENCE,
                "arguments": copy_durable_json_value(self.arguments, "arguments"),
            }
        projected = copy_durable_json_value(self.arguments, "arguments")
        if self.targeted_tool_grant_id is not None and "tool_ref" in projected:
            projected["tool_ref"] = TARGETED_TOOL_TRANSCRIPT_REFERENCE
        return projected


ApprovalPolicyKind = Literal["taint_aware", "approval_floor", "mandatory_control"]


class ApprovalTaintSource(BaseModel):
    """A tool call whose result added taint labels that a protected tool matched.

    ``event_sequence`` is the durable sequence of the call's terminal event;
    ``None`` means an earlier call in the same tool round, which has not run yet.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_name: str
    event_sequence: StrictInt | None = Field(default=None, ge=1)
    taint_labels: list[str]

    @field_validator("tool_name")
    @classmethod
    def validate_tool_name(cls, value: str) -> str:
        return require_durable_clean_nonblank(value, "tool_name")

    @field_validator("taint_labels", mode="before")
    @classmethod
    def validate_taint_labels(cls, value: Any) -> list[str]:
        return _copy_label_list(value, "taint_labels")


class ApprovalContext(BaseModel):
    """What kind of action an approval is for and why it was asked, as the runtime saw it.

    Every value is a name the application chose (a tool's declared effect, a
    policy kind, taint labels, tool names) or a durable event sequence, never
    model or outside text, so it is shown without an argument review policy.
    ``policy`` names the policy that asked when the runtime can tell:
    ``taint_aware`` (``TaintAwareToolPolicy`` matched ``matched_taint_labels``),
    ``mandatory_control`` or ``approval_floor`` (a tool's ``approval_reason``).
    ``taint_sources`` holds, for each matched label, the earliest call whose
    result added it; a label seeded by the run request or the session's
    metadata has none.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_effect: Literal["none", "idempotent", "external"]
    policy: ApprovalPolicyKind | None = None
    matched_taint_labels: list[str] = Field(default_factory=list)
    taint_sources: list[ApprovalTaintSource] = Field(default_factory=list)

    @field_validator("matched_taint_labels", mode="before")
    @classmethod
    def validate_matched_taint_labels(cls, value: Any) -> list[str]:
        return _copy_label_list(value, "matched_taint_labels")


def _copy_label_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list | tuple):
        raise TypeError(f"{field_name} must be a list of strings.")
    return [require_durable_clean_nonblank(item, field_name) for item in value]


class PendingToolApproval(BaseModel):
    """Durable checkpoint state for a tool call waiting on caller approval.

    ``max_steps``, ``limits``, ``budget_limits``, and ``retry_policy`` persist
    the original run's configuration across the approval pause so resolving
    the approval resumes with the same config instead of fresh defaults. A
    resolution request may restate those values only when they preserve the
    invocation's frozen execution profile. They are optional so checkpoints
    written before this state existed still load.
    Loop policies are runtime callables and cannot be checkpointed; they must
    be re-supplied on the resolution request when needed.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    approval_id: str
    tool_round_id: str
    model_step_id: str
    model_attempt_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    agent_name: str
    environment_name: str | None = None
    workspace_id: str | None = None
    # Whether the application named the workspace, as pause-time policy saw it.
    workspace_id_explicit: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    task_id: str | None = None
    execution_profile_fingerprint: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )
    # Required private checkpoint authority indicating whether any executable
    # argument or argument-derived policy output may be copied into the public
    # approval event. Checkpoints without positive two-state evidence are not
    # executable across this prerelease contract boundary.
    publish_arguments: SkipJsonSchema[StrictBool]
    secret_resolution_scope: Literal["static", "dynamic", "unknown"] = "unknown"
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[PendingToolCallApproval]
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    max_steps_unbounded: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    limits: RunLimits | None = None
    run_limit_accounting: RunLimitAccountingContext | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    expires_at: datetime | None = None
    # Whether an interrupted approved IDEMPOTENT call may be replayed once under its
    # original idempotency key after its worker dies.
    replay_after_worker_loss: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    # The gating call's effect and why it was asked, for the person deciding.
    approval_context: ApprovalContext | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_step_limit_authority(self):
        if self.max_steps_unbounded is True and self.max_steps is not None:
            raise ValueError("Unlimited-step authority cannot also carry a step cap.")
        return self

    @field_validator("expires_at")
    @classmethod
    def validate_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("expires_at must be timezone-aware.")
        return value.astimezone(UTC)

    @classmethod
    def from_event(cls, event: Event) -> PendingToolApproval:
        """Parse a legacy approval event that retains complete arguments.

        Current quarantined events must be parsed as
        :class:`PendingToolApprovalEventView`; they cannot produce executable
        checkpoint state with fabricated empty arguments.
        """
        pending, arguments_quarantined = _validated_pending_tool_approval_event(event)
        if arguments_quarantined:
            raise ValueError(
                "Approval-request event arguments are quarantined; parse it as a "
                "PendingToolApprovalEventView."
            )
        return pending

    @field_validator("approval_id", "tool_call_id", "tool_name", "agent_name")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_tool_round_identity(self) -> PendingToolApproval:
        ToolRoundIdentity(
            tool_round_id=self.tool_round_id,
            model_step_id=self.model_step_id,
            model_attempt_id=self.model_attempt_id,
        )
        gating_calls = [call for call in self.tool_calls if call.tool_call_id == self.tool_call_id]
        if len(gating_calls) != 1:
            raise ValueError(
                "Pending tool approval must identify exactly one call in its tool round."
            )
        gating_call = gating_calls[0]
        if gating_call.tool_name != self.tool_name or gating_call.arguments != self.arguments:
            raise ValueError(
                "Pending tool approval call details do not match its tool-round record."
            )
        if self.run_limit_accounting is not None and not has_run_limit_accounting_authority(
            self.limits,
            self.budget_limits,
        ):
            raise ValueError("run_limit_accounting requires active run-scoped authority.")
        return self

    @field_validator("environment_name", "workspace_id", "task_id", "reason")
    @classmethod
    def validate_optional_nonblank_fields(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        if info.field_name == "reason":
            return require_durable_nonblank(value, info.field_name)
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("arguments", "metadata", mode="before")
    @classmethod
    def copy_json_fields(cls, value: dict[str, Any], info) -> dict[str, Any]:
        if info.field_name == "metadata":
            return copy_durable_metadata(value)
        return copy_durable_json_value(value, info.field_name)

    @field_validator("structured_output")
    @classmethod
    def copy_structured_output(
        cls,
        value: StructuredOutputSpec | None,
    ) -> StructuredOutputSpec | None:
        return copy_structured_output_spec(value)

    @field_validator("tool_calls")
    @classmethod
    def copy_tool_calls(
        cls,
        value: list[PendingToolCallApproval],
    ) -> list[PendingToolCallApproval]:
        return copy_distinct_pending_tool_call_approvals(
            value,
            owner="Pending tool approval",
        )

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits | None) -> RunLimits | None:
        if value is None:
            return None
        return copy_run_limits(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_budget_limits(value, field_name="budget_limits")

    @field_validator("retry_policy")
    @classmethod
    def copy_retry(cls, value: RetryPolicy | None) -> RetryPolicy | None:
        if value is None:
            return None
        return copy_retry_policy(value)


class PendingPlannedToolRunEventView(BaseModel):
    """A planned run in an approval event; ``arguments`` is ``None`` when they are left out."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_name: str
    arguments: dict[str, Any] | None
    place: str
    key: str
    needs_approval: StrictBool
    reason: str | None = None
    taint_labels: list[str] = Field(default_factory=list)


class PendingToolCallApprovalEventView(BaseModel):
    """Non-executable projection of one call in an approval event."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_call_id: str
    tool_name: str
    arguments_state: Literal["finalized", "quarantined"]
    arguments: dict[str, Any] | None
    policy_evidence: ToolPolicyEvidence | None = None
    policy_decision: str | None = None
    command_denial_code: CommandDenialCode | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    active_taint_labels: list[str] = Field(default_factory=list)
    planned_runs: tuple[PendingPlannedToolRunEventView, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @field_validator("arguments", "metadata", mode="before")
    @classmethod
    def copy_json_fields(cls, value: dict[str, Any] | None, info):
        if info.field_name == "metadata":
            return copy_durable_metadata(value)
        if value is None:
            return None
        return copy_durable_json_value(value, info.field_name)

    @field_validator("active_taint_labels", mode="before")
    @classmethod
    def copy_active_taint_labels(cls, value: list[str]) -> list[str]:
        return list(value)

    @model_validator(mode="after")
    def validate_argument_projection(self) -> PendingToolCallApprovalEventView:
        if (self.arguments_state == "quarantined") != (self.arguments is None):
            raise ValueError(
                "Quarantined approval-event arguments must be unavailable, and finalized "
                "arguments must be an object."
            )
        return self


class PendingToolApprovalEventView(BaseModel):
    """Typed approval-event projection with explicit argument availability."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    approval_id: str
    tool_round_id: str
    model_step_id: str
    model_attempt_id: str
    tool_call_id: str
    tool_name: str
    arguments_state: Literal["finalized", "quarantined"]
    arguments: dict[str, Any] | None
    agent_name: str
    environment_name: str | None = None
    workspace_id: str | None = None
    workspace_id_explicit: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    task_id: str | None = None
    execution_profile_fingerprint: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[PendingToolCallApprovalEventView]
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    limits: RunLimits | None = None
    budget_limits: tuple[BudgetLimit, ...] | None = None
    retry_policy: RetryPolicy | None = None
    expires_at: datetime | None = None
    replay_after_worker_loss: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    approval_context: ApprovalContext | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("arguments", "metadata", mode="before")
    @classmethod
    def copy_json_fields(cls, value: dict[str, Any] | None, info):
        if info.field_name == "metadata":
            return copy_durable_metadata(value)
        if value is None:
            return None
        return copy_durable_json_value(value, info.field_name)

    @field_validator("tool_calls")
    @classmethod
    def copy_tool_calls(
        cls,
        value: list[PendingToolCallApprovalEventView],
    ) -> list[PendingToolCallApprovalEventView]:
        return [
            PendingToolCallApprovalEventView.model_validate(
                call.model_dump(mode="python", warnings=False)
            )
            for call in value
        ]

    @field_validator("structured_output")
    @classmethod
    def copy_structured_output(
        cls,
        value: StructuredOutputSpec | None,
    ) -> StructuredOutputSpec | None:
        return copy_structured_output_spec(value)

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits | None) -> RunLimits | None:
        if value is None:
            return None
        return copy_run_limits(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...] | None:
        if value is None:
            return None
        return copy_budget_limits(value, field_name="budget_limits")

    @field_validator("thinking")
    @classmethod
    def copy_thinking(cls, value: ThinkingConfig | None) -> ThinkingConfig | None:
        if value is None:
            return None
        if type(value) is not ThinkingConfig:
            raise TypeError("Thinking config must be a ThinkingConfig instance.")
        return ThinkingConfig.model_validate(value.model_dump(mode="python"))

    @field_validator("retry_policy")
    @classmethod
    def copy_retry(cls, value: RetryPolicy | None) -> RetryPolicy | None:
        if value is None:
            return None
        return copy_retry_policy(value)

    @model_validator(mode="after")
    def validate_argument_projection(self) -> PendingToolApprovalEventView:
        if (self.arguments_state == "quarantined") != (self.arguments is None):
            raise ValueError(
                "Quarantined approval-event arguments must be unavailable, and finalized "
                "arguments must be an object."
            )
        if any(call.arguments_state != self.arguments_state for call in self.tool_calls):
            raise ValueError("Approval-event argument states must agree across the tool round.")
        gating_calls = [call for call in self.tool_calls if call.tool_call_id == self.tool_call_id]
        if len(gating_calls) != 1:
            raise ValueError(
                "Pending approval event must identify exactly one call in its tool round."
            )
        gating_call = gating_calls[0]
        if gating_call.tool_name != self.tool_name or gating_call.arguments != self.arguments:
            raise ValueError(
                "Pending approval event call details do not match its tool-round record."
            )
        return self

    @classmethod
    def from_event(cls, event: Event) -> PendingToolApprovalEventView:
        """Parse a complete legacy or quarantined current approval event."""

        pending, arguments_quarantined = _validated_pending_tool_approval_event(event)
        state: Literal["finalized", "quarantined"] = (
            "quarantined" if arguments_quarantined else "finalized"
        )
        payload = pending.model_dump(mode="python")
        # Private execution controls stay out of the public view. The profile
        # fingerprint is retained because it is redacted invocation evidence.
        payload.pop("publish_arguments", None)
        payload.pop("secret_resolution_scope", None)
        payload.pop("run_limit_accounting", None)
        payload.pop("max_steps_unbounded", None)
        payload["arguments_state"] = state
        payload["arguments"] = None if arguments_quarantined else pending.arguments
        payload["tool_calls"] = [
            {
                **call.model_dump(
                    mode="python",
                    exclude={
                        "model_tool_name",
                        "targeted_tool_grant_id",
                        "targeted_tool_invocation",
                        "targeted_tool_rejection",
                        "literal_redaction_marker",
                    },
                ),
                "arguments_state": state,
                "arguments": None if arguments_quarantined else call.arguments,
                "planned_runs": [
                    {**run.model_dump(), "arguments": None}
                    if arguments_quarantined
                    else run.model_dump()
                    for run in call.planned_runs
                ],
            }
            for call in pending.tool_calls
        ]
        return cls.model_validate(payload)


def _validated_pending_tool_approval_event(
    event: Event,
) -> tuple[PendingToolApproval, bool]:
    """Validate event identity while keeping quarantine state explicit."""

    if event.type != EventType.TOOL_CALL_APPROVAL_REQUESTED:
        raise ValueError(
            "Pending approval event parsing expects a "
            f"{EventType.TOOL_CALL_APPROVAL_REQUESTED.value} event, got {str(event.type)!r}."
        )
    approval = (event.payload or {}).get("approval")
    if not isinstance(approval, dict):
        raise ValueError(
            "Event payload has no 'approval' object; expected a "
            "tool.call.approval_requested event payload."
        )
    validation_view, arguments_quarantined = pause_checkpoint_validation_view(
        approval,
        pause_kind="approval",
    )
    pending = PendingToolApproval.model_validate(validation_view)
    expected = {
        "approval_id": pending.approval_id,
        "tool_call_id": pending.tool_call_id,
        "model_step_id": pending.model_step_id,
        "model_attempt_id": pending.model_attempt_id,
        "tool_round_id": pending.tool_round_id,
    }
    if any(event.payload.get(key) != value for key, value in expected.items()):
        raise ValueError("Approval-request event identity does not match its nested approval.")
    pending_tool_call_for_approval_event(event=event, approval=pending)
    return pending, arguments_quarantined


_PENDING_TOOL_APPROVAL_EVENT_PROJECTION_KEYS = tuple(PendingToolApprovalEventView.model_fields)


def _copy_approval_resume_fields(
    request: ToolApprovalRequest | ToolApprovalRecoveryRequest,
) -> dict[str, Any]:
    """Copy the run configuration shared by both approval continuation requests."""

    return {
        "task_worker_id": request.task_worker_id,
        "task_handoff_id": request.task_handoff_id,
        "reason": request.reason,
        "metadata": copy_durable_metadata(request.metadata),
        "resolved_by": copy_resolution_actor(request.resolved_by),
        "max_steps": request.max_steps,
        "limits": copy_run_limits(request.limits) if request.limits is not None else None,
        "budget_limits": (
            copy_request_budget_limits(request.budget_limits)
            if request.budget_limits is not None
            else None
        ),
        "retry_policy": (copy_retry_policy(request.retry_policy) if request.retry_policy else None),
        "structured_output": copy_structured_output_spec(request.structured_output),
        "thinking": request.thinking,
        "loop_policies": validate_loop_policies(
            request.loop_policies,
            field_name="loop_policies",
        ),
    }


def copy_approved_tool_arguments(value: Any) -> dict[str, Any] | None:
    """Copy approved arguments as one bounded durable JSON object."""

    if value is None:
        return None
    copied = copy_durable_json_object(value, "arguments")
    if not json_utf8_size_within_limit(copied, MAX_APPROVED_TOOL_ARGUMENTS_BYTES):
        raise ValueError(
            "arguments exceed the maximum encoded size of "
            f"{MAX_APPROVED_TOOL_ARGUMENTS_BYTES} bytes."
        )
    return copied


def copy_public_tool_approval_request(request: ToolApprovalRequest) -> ToolApprovalRequest:
    """Copy a caller's resolution, refusing grant metadata only the grant service sets.

    ``cayu:authorization_grant`` is accepted only as the exact marker the grant
    service issued on this request object; ``cayu:authorization_grant_offer``
    belongs to policy results and is never accepted on a resolution.
    """

    copied = copy_tool_approval_request(request)
    if copied.arguments is not None and TOOL_AUTHORIZATION_GRANT_METADATA_KEY in copied.metadata:
        # A grant generalizes the call that was approved, never arguments the
        # person rejected by changing them.
        raise ToolApprovalArgumentsRefused(
            "An approval that creates an authorization grant cannot change the call's arguments."
        )
    issued = request._issued_authorization_grant
    if TOOL_AUTHORIZATION_GRANT_OFFER_METADATA_KEY in copied.metadata or (
        TOOL_AUTHORIZATION_GRANT_METADATA_KEY in copied.metadata
        and (issued is None or copied.metadata[TOOL_AUTHORIZATION_GRANT_METADATA_KEY] != issued)
    ):
        raise ValueError(
            "Authorization grant metadata is reserved for the grant service; use "
            "ToolAuthorizationGrantService.approve_and_grant to approve and grant."
        )
    return copied


def copy_tool_approval_request(request: ToolApprovalRequest) -> ToolApprovalRequest:
    if type(request) is not ToolApprovalRequest:
        raise TypeError("Tool approval resolution requires a ToolApprovalRequest.")
    copied = ToolApprovalRequest(
        review_reference=(
            None
            if request.review_reference is None
            else HumanReviewReference.model_validate(request.review_reference.model_dump())
        ),
        session_id=request.session_id,
        approval_id=request.approval_id,
        tool_round_id=request.tool_round_id,
        tool_call_id=request.tool_call_id,
        decision=request.decision,
        arguments=copy_approved_tool_arguments(request.arguments),
        **_copy_approval_resume_fields(request),
        # Omitted stays omitted, so the copy's explicit fields match the caller's.
        **(
            {}
            if request.execution_deadline is None
            else {"execution_deadline": request.execution_deadline}
        ),
        **(
            {}
            if request.profile_adoption is None
            else {"profile_adoption": request.profile_adoption}
        ),
    )
    copied._knowledge_withheld = request._knowledge_withheld
    copied._knowledge_as_seen = request._knowledge_as_seen
    return copied


def copy_tool_approval_recovery_request(
    request: ToolApprovalRecoveryRequest,
) -> ToolApprovalRecoveryRequest:
    if type(request) is not ToolApprovalRecoveryRequest:
        raise TypeError("Tool approval recovery requires a ToolApprovalRecoveryRequest.")
    return ToolApprovalRecoveryRequest(
        review_reference=(
            None
            if request.review_reference is None
            else HumanReviewReference.model_validate(request.review_reference.model_dump())
        ),
        session_id=request.session_id,
        approval_id=request.approval_id,
        tool_round_id=request.tool_round_id,
        tool_call_id=request.tool_call_id,
        outcome=request.outcome,
        message=request.message,
        structured=copy_durable_json_value(request.structured, "structured"),
        artifacts=copy_durable_json_value(request.artifacts, "artifacts"),
        **_copy_approval_resume_fields(request),
    )


def copy_pending_tool_approval(approval: PendingToolApproval) -> PendingToolApproval:
    if type(approval) is not PendingToolApproval:
        raise TypeError("Pending tool approval must be a PendingToolApproval.")
    return PendingToolApproval(
        approval_id=approval.approval_id,
        tool_round_id=approval.tool_round_id,
        model_step_id=approval.model_step_id,
        model_attempt_id=approval.model_attempt_id,
        tool_call_id=approval.tool_call_id,
        tool_name=approval.tool_name,
        arguments=copy_durable_json_value(approval.arguments, "arguments"),
        agent_name=approval.agent_name,
        environment_name=approval.environment_name,
        workspace_id=approval.workspace_id,
        workspace_id_explicit=approval.workspace_id_explicit,
        task_id=approval.task_id,
        execution_profile_fingerprint=approval.execution_profile_fingerprint,
        publish_arguments=approval.publish_arguments,
        secret_resolution_scope=approval.secret_resolution_scope,
        reason=approval.reason,
        metadata=copy_durable_metadata(approval.metadata),
        tool_calls=[copy_pending_tool_call_approval(call) for call in approval.tool_calls],
        structured_output=copy_structured_output_spec(approval.structured_output),
        thinking=approval.thinking,
        max_steps=approval.max_steps,
        max_steps_unbounded=approval.max_steps_unbounded,
        limits=copy_run_limits(approval.limits) if approval.limits is not None else None,
        run_limit_accounting=approval.run_limit_accounting,
        budget_limits=(
            copy_budget_limits(approval.budget_limits, field_name="budget_limits")
            if approval.budget_limits is not None
            else None
        ),
        retry_policy=copy_retry_policy(approval.retry_policy) if approval.retry_policy else None,
        expires_at=approval.expires_at,
        replay_after_worker_loss=approval.replay_after_worker_loss,
        approval_context=approval.approval_context,
    )


def copy_pending_tool_call_approval(
    call: PendingToolCallApproval,
) -> PendingToolCallApproval:
    if type(call) is not PendingToolCallApproval:
        raise TypeError("Pending tool call approval must be a PendingToolCallApproval.")
    return PendingToolCallApproval(
        tool_call_id=call.tool_call_id,
        tool_name=call.tool_name,
        arguments=copy_durable_json_value(call.arguments, "arguments"),
        arguments_state=call.arguments_state,
        targeted_tool_grant_id=call.targeted_tool_grant_id,
        model_tool_name=call.model_tool_name,
        targeted_tool_invocation=call.targeted_tool_invocation,
        targeted_tool_rejection=call.targeted_tool_rejection,
        literal_redaction_marker=call.literal_redaction_marker,
        policy_evidence=call.policy_evidence,
        policy_decision=call.policy_decision,
        command_denial_code=call.command_denial_code,
        reason=call.reason,
        metadata=copy_durable_metadata(call.metadata),
        active_taint_labels=list(call.active_taint_labels),
        planned_runs=call.planned_runs,
    )


def pending_tool_call_for_approval_event(
    *,
    event: Event,
    approval: PendingToolApproval | PendingToolApprovalEventView,
) -> PendingToolCallApproval | PendingToolCallApprovalEventView:
    """Return the exact pending call described by one approval lifecycle event."""

    tool_call_id = event.payload.get("tool_call_id")
    pending_call = next(
        (
            call
            for call in approval.tool_calls
            if type(tool_call_id) is str and call.tool_call_id == tool_call_id
        ),
        None,
    )
    if (
        pending_call is None
        or event.tool_name != pending_call.tool_name
        or event.agent_name != approval.agent_name
        or event.environment_name != approval.environment_name
    ):
        raise ValueError(
            "Approval lifecycle event descriptor does not match its pending tool call."
        )
    return pending_call


def copy_distinct_pending_tool_call_approvals(
    calls: list[PendingToolCallApproval],
    *,
    owner: str,
) -> list[PendingToolCallApproval]:
    copied = [copy_pending_tool_call_approval(call) for call in calls]
    if not copied:
        raise ValueError(f"{owner} must include tool calls.")
    tool_call_ids = [call.tool_call_id for call in copied]
    if len(tool_call_ids) != len(set(tool_call_ids)):
        raise ValueError(f"{owner} contains duplicate tool-call identities.")
    return copied
