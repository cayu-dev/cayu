from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from cayu._validation import copy_durable_json_object, require_durable_clean_nonblank
from cayu._workspace_mutation import WorkspaceMutationProcessFence
from cayu.agents import AgentSpec
from cayu.context.base import ContextPolicy
from cayu.environments.admission import ExecutionEnvironmentAuthority, ExecutionRequirements
from cayu.environments.base import Environment, EnvironmentSpec, NoEnvironment
from cayu.environments.bindings import BoundWorkspace
from cayu.environments.factory import EnvironmentFactory, EnvironmentFactoryResult
from cayu.observability.hooks import RuntimeHook
from cayu.providers.base import ModelProvider, UsageDialect
from cayu.providers.hosted import HostedTool
from cayu.runners.base import RunnerExecutionAdmissionObserver
from cayu.runtime._child_session_identity import ChildSessionRecoveryMatcher
from cayu.runtime._environment_exposure import _EnvironmentExposure
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools._argument_publication import argument_presence_fields
from cayu.tools._policy_evidence import ToolPolicyEvidence
from cayu.tools.base import (
    DurableToolRecovery,
    Tool,
    ToolEffect,
    ToolExecutionRequirement,
    ToolResult,
)
from cayu.tools.discovery import ToolDiscoveryMode
from cayu.tools.display import ToolDisplay
from cayu.tools.exposure import ToolExposureMode
from cayu.tools.grants import (
    TARGETED_TOOL_TRANSCRIPT_REFERENCE,
    RejectedTargetedToolInvocation,
    ResolvedTargetedToolInvocation,
    validate_targeted_tool_digest,
)
from cayu.tools.inference import AuxiliaryInferencePolicy
from cayu.tools.policy import ToolPolicy, ToolPolicyResult
from cayu.tools.targeted_projection import TargetedToolMode
from cayu.vaults.redaction import contains_redacted_secret

if TYPE_CHECKING:
    from cayu.approvals.tools import PendingPlannedToolRun
    from cayu.knowledge.scopes import AgentKnowledgeScope
    from cayu.mcp.tools import McpToolset
    from cayu.runtime._tool_effect_reconciliation import RegisteredToolEffectReconciler
    from cayu.runtime.loop_policies import LoopPolicy
    from cayu.sessions.child_context import ChildSessionContextContributor
    from cayu.sessions.records import Session
    from cayu.tools.catalogue import ToolCatalogSnapshot
    from cayu.tools.exposure import (
        RegisteredToolCapability,
        ResolvedToolExposure,
        ToolExposurePolicy,
    )


@dataclass(frozen=True)
class RegisteredAgent:
    spec: AgentSpec
    tools: Mapping[str, RegisteredTool]
    hosted_tools: tuple[HostedTool, ...] = ()


@dataclass(frozen=True)
class RegisteredAgentState:
    spec: AgentSpec
    tools: Mapping[str, RegisteredTool]
    runtime_tools: Mapping[str, RegisteredTool]
    tool_catalogue: ToolCatalogSnapshot
    tool_capabilities: tuple[RegisteredToolCapability, ...]
    all_registered_tool_exposure: ResolvedToolExposure
    tool_exposure_policy: ToolExposurePolicy
    tool_exposure_policy_execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    targeted_tool_mode: TargetedToolMode | None
    tool_discovery_mode: ToolDiscoveryMode | None
    hosted_tools: tuple[HostedTool, ...]
    context_policy: ContextPolicy
    context_policy_execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    context_overflow_policy: ContextPolicy | None
    context_overflow_policy_execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    tool_policy: ToolPolicy
    tool_policy_execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    runtime_hooks: tuple[RegisteredRuntimeHook, ...]
    loop_policies: tuple[LoopPolicy, ...]
    loop_policy_execution_profile_identities: tuple[ExecutionProfileBehaviorIdentity | None, ...]
    execution_requirements: ExecutionRequirements
    # The environment a new run without ``environment_name`` uses: a registered
    # name, ``NO_ENVIRONMENT``, or ``None`` for the application default.
    default_environment_name: str | NoEnvironment | None = None
    context_behavior_execution_profile_identities: Mapping[
        int, ExecutionProfileBehaviorIdentity | None
    ] = field(default_factory=dict)
    mcp_toolsets: tuple[McpToolset, ...] = ()
    registration_source: str | None = None
    registration_symbol: str | None = None
    child_session_context_contributor: ChildSessionContextContributor | None = None
    tool_exposure_mode: ToolExposureMode = ToolExposureMode.FILTERED_TOOLS
    # A fork-controller body is a host agent plus one enrolled controller's
    # served tools. It runs only as an overlay fork; host policies and budgets
    # keyed by agent name keep applying through ``policy_agent_name``.
    fork_controller_name: str | None = None
    fork_controller_base_agent: str | None = None
    fork_controller_tool_names: frozenset[str] = frozenset()
    # The model slot whose binding chooses new sessions' model, and which Gateway requests name.
    model_slot: str | None = None
    # Registered tools only application code may propose (``propose_tool_call``). They
    # are never offered to the model, and a call is admitted only when it matches the
    # proposal session's runtime-owned record.
    proposal_tool_names: frozenset[str] = frozenset()
    # Narrows the knowledge this agent's sessions read and write (``AgentKnowledgeScope``).
    knowledge_scope: AgentKnowledgeScope | None = None

    def session_context_policies(
        self,
        *,
        provider_name: str,
        provider: ModelProvider | None,
        model: str,
        session: Session | None = None,
    ) -> tuple[ContextPolicy, ContextPolicy | None]:
        """The context and overflow policies a request to ``provider_name``/``model`` uses.

        An agent on a model slot can run on another model than its own; its compaction
        then summarizes with that model (``session_model_context_policy``). On a failover
        candidate of another provider, a compactor on the session's own provider uses the
        session's model. A candidate's profile is built without ``session``: the profile of
        the session's own target, the first of the same failover plan, names that model.
        """

        targets = {} if session is None else {session.provider_name: session.model}
        targets[provider_name] = model
        if self.model_slot is None or set(targets.values()) == {self.spec.model}:
            return self.context_policy, self.context_overflow_policy
        from cayu.context._session_model import session_model_context_policy

        request = self.spec.model_copy(update={"provider_name": provider_name, "model": model})

        def follow(policy: ContextPolicy) -> ContextPolicy:
            return session_model_context_policy(
                policy, agent=self.spec, request=request, provider=provider, targets=targets
            )

        overflow = self.context_overflow_policy
        return follow(self.context_policy), None if overflow is None else follow(overflow)

    def executable_tool(self, name: str) -> RegisteredTool | None:
        """Resolve an application or runtime-owned executable without merging catalogues."""

        registered = self.tools.get(name)
        return registered if registered is not None else self.runtime_tools.get(name)

    def taint_source_names(self, name: str) -> tuple[str, ...]:
        """The names whose taint a call of ``name`` brings: its own, and each tool's it may run."""

        registered = self.executable_tool(name)
        inner = () if registered is None else registered.runs_tools
        return (name, *(tool.name for tool in inner))

    @property
    def policy_agent_name(self) -> str:
        """Return the host agent whose policies and budgets govern this body."""

        return self.fork_controller_base_agent or self.spec.name

    @property
    def executable_tool_names(self) -> frozenset[str]:
        """Return every name executable through the ordinary tool lifecycle."""

        return frozenset((*self.tools, *self.runtime_tools))


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    schema: dict[str, Any]
    parallel_safe: bool
    effect: ToolEffect
    publish_arguments: bool
    workspace_mutation: bool
    execution_contract: dict[str, Any]
    execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    command_policy_execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    tool: Tool
    display: ToolDisplay | None = None
    execution_requirements: tuple[ToolExecutionRequirement, ...] = ()
    auxiliary_inference: AuxiliaryInferencePolicy | None = None
    retain_arguments_for_model: bool = False
    child_session_recovery: ChildSessionRecoveryMatcher | None = None
    durable_tool_recovery: DurableToolRecovery | None = None
    effect_reconciler: RegisteredToolEffectReconciler | None = None
    #: The tools this one may run in another place (``Tool.runs_tools``).
    runs_tools: tuple[RegisteredTool, ...] = ()


@dataclass(frozen=True)
class RegisteredRuntimeHook:
    """A runtime hook paired with its validated, registration-time identity."""

    name: str
    execution_profile_identity: ExecutionProfileBehaviorIdentity | None
    hook: RuntimeHook

    def __post_init__(self) -> None:
        if not isinstance(self.hook, RuntimeHook):
            raise TypeError("Registered runtime hook must contain a RuntimeHook instance.")
        object.__setattr__(
            self,
            "name",
            require_durable_clean_nonblank(self.name, "runtime_hook.name"),
        )


@dataclass(frozen=True)
class RegisteredProvider:
    name: str
    provider: ModelProvider
    execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None
    model_patterns: tuple[str, ...] = ()
    registration_source: str | None = None
    registration_symbol: str | None = None
    usage_dialect: UsageDialect = UsageDialect.AUTO


@dataclass(frozen=True)
class RegisteredEnvironment:
    spec: EnvironmentSpec
    environment: Environment
    runner_execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None
    factory_execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None
    factory: EnvironmentFactory | None = None
    # Capability provenance survives factory materialization without retaining
    # the live factory as part of the session-owned environment lifecycle.
    factory_backed: bool = False
    factory_secret_resolution_scope: Literal["static", "dynamic"] = "dynamic"
    bound_workspace: BoundWorkspace | None = None
    binding_payload: dict[str, Any] | None = None
    execution_candidate: str | None = None
    execution_candidate_declared: bool = False
    execution_admission_observer: RunnerExecutionAdmissionObserver | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    execution_environment_authority: ExecutionEnvironmentAuthority | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    environment_exposure: _EnvironmentExposure | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    unclaimed_factory_result: EnvironmentFactoryResult | None = None
    # A successfully bound virtual-egress result remains the exact live owner
    # that can be parked at an invocation boundary for governed adoption.
    retained_factory_result: EnvironmentFactoryResult | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    preserve_factory_allocation: bool = False
    # Opaque identity for one recoverable process-external allocation. This is
    # stable across a factory reconnect but absent for process-local/static
    # environments, which must not claim browser continuity after restart.
    live_allocation_fingerprint: str | None = None
    # Durable namespace minted only after positively settled terminal disposal.
    allocation_generation: str | None = None
    registration_source: str | None = None
    registration_symbol: str | None = None
    # Runtime-owned authority for one concrete environment/binding generation.
    # Factory materialization receives a fresh value; copies and the subsequent
    # binding transfer retain it. A fresh process therefore cannot accidentally
    # claim attribution for a prior process's live workspace handle.
    binding_generation_id: str = field(
        default_factory=lambda: f"wbind_{uuid4().hex}",
        compare=False,
    )
    # Made for each bind, and stored with its copy-back. A static environment keeps its
    # generation in every turn, so that can't say whose copy-back a record is about. A
    # recovery's bind takes over the one whose copy-back it owes.
    bind_id: str | None = field(default=None, compare=False)
    workspace_mutation_fence: WorkspaceMutationProcessFence = field(
        default_factory=WorkspaceMutationProcessFence,
        compare=False,
        repr=False,
    )


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]
    arguments_state: Literal["finalized", "unavailable"] = "finalized"
    targeted_tool_grant_id: str | None = None
    model_tool_name: str | None = None
    targeted_tool_invocation: ResolvedTargetedToolInvocation | None = None
    targeted_tool_rejection: RejectedTargetedToolInvocation | None = None
    # See ``PendingToolCallApproval.literal_redaction_marker``. It holds only
    # while the arguments quote the marker, so a copy that drops them drops it.
    # It is evidence about the arguments, not part of the call's identity.
    literal_redaction_marker: bool = field(default=False, compare=False)
    # The runs a person approved with this call (``Tool.planned_runs``). Like the marker, it is
    # not part of the call's identity.
    planned_runs: tuple[PendingPlannedToolRun, ...] = field(default=(), compare=False)
    argument_presence: dict[str, Any] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "argument_presence", argument_presence_fields(self.arguments))
        if type(self.literal_redaction_marker) is not bool:
            raise TypeError("literal_redaction_marker must be a bool.")
        if self.literal_redaction_marker and not contains_redacted_secret(self.arguments):
            object.__setattr__(self, "literal_redaction_marker", False)
        if self.targeted_tool_grant_id is not None:
            validate_targeted_tool_digest(
                self.targeted_tool_grant_id,
                "targeted_tool_grant_id",
            )
            if (
                self.model_tool_name is not None
                and self.targeted_tool_invocation is None
                and self.targeted_tool_rejection is None
            ):
                raise ValueError(
                    "An unresolved targeted grant selection cannot carry a model alias."
                )
        if (self.targeted_tool_invocation is not None) and (
            self.targeted_tool_rejection is not None
        ):
            raise ValueError("A tool call cannot be both resolved and rejected.")
        if self.targeted_tool_invocation is not None:
            invocation = self.targeted_tool_invocation
            if (
                self.model_tool_name != invocation.model_tool_name
                or self.name != invocation.effective_tool_name
                or self.id != invocation.outer_tool_call_id
            ):
                raise ValueError("Resolved targeted invocation conflicts with its tool call.")
            if (
                self.targeted_tool_grant_id is not None
                and self.targeted_tool_grant_id != invocation.grant_id
            ):
                raise ValueError("Targeted grant selection conflicts with its resolved invocation.")
        if self.targeted_tool_rejection is not None:
            rejection = self.targeted_tool_rejection
            if (
                self.model_tool_name != rejection.model_tool_name
                or self.name != rejection.model_tool_name
            ):
                raise ValueError("Rejected targeted invocation conflicts with its model call.")
        if self.model_tool_name is not None and (
            self.targeted_tool_invocation is None and self.targeted_tool_rejection is None
        ):
            raise ValueError("A model tool alias requires targeted invocation evidence.")

    @property
    def transcript_tool_name(self) -> str:
        return self.model_tool_name or self.name

    @property
    def transcript_arguments(self) -> dict[str, Any]:
        if self.targeted_tool_invocation is None:
            projected = copy_durable_json_object(self.arguments, "tool_call.arguments")
            if self.targeted_tool_grant_id is not None and "tool_ref" in projected:
                projected["tool_ref"] = TARGETED_TOOL_TRANSCRIPT_REFERENCE
            return projected
        if self.targeted_tool_invocation.dispatch_kind == "gateway":
            return {
                "tool_ref": TARGETED_TOOL_TRANSCRIPT_REFERENCE,
                "arguments": copy_durable_json_object(
                    self.arguments,
                    "tool_call.arguments",
                ),
            }
        return copy_durable_json_object(self.arguments, "tool_call.arguments")


def copy_tool_call_request(
    value: ToolCallRequest,
    *,
    arguments: dict[str, Any] | None = None,
    arguments_state: Literal["finalized", "unavailable"] | None = None,
) -> ToolCallRequest:
    """Return a detached copy without losing targeted-tool dual identity."""

    if type(value) is not ToolCallRequest:
        raise TypeError("value must be a ToolCallRequest.")
    return ToolCallRequest(
        id=value.id,
        name=value.name,
        arguments=copy_durable_json_object(
            value.arguments if arguments is None else arguments,
            "tool_call.arguments",
        ),
        arguments_state=value.arguments_state if arguments_state is None else arguments_state,
        targeted_tool_grant_id=value.targeted_tool_grant_id,
        model_tool_name=value.model_tool_name,
        targeted_tool_invocation=(
            None
            if value.targeted_tool_invocation is None
            else ResolvedTargetedToolInvocation.model_validate(
                value.targeted_tool_invocation.model_dump(mode="python")
            )
        ),
        targeted_tool_rejection=(
            None
            if value.targeted_tool_rejection is None
            else RejectedTargetedToolInvocation.model_validate(
                value.targeted_tool_rejection.model_dump(mode="python")
            )
        ),
        literal_redaction_marker=value.literal_redaction_marker
        and (arguments is None or arguments == value.arguments),
        planned_runs=(
            value.planned_runs if arguments is None or arguments == value.arguments else ()
        ),
    )


@dataclass(frozen=True)
class ToolCallOutcome:
    call: ToolCallRequest
    result: ToolResult


@dataclass(frozen=True)
class ToolCallPolicyOutcome:
    call: ToolCallRequest
    result: ToolPolicyResult | None
    evidence: ToolPolicyEvidence


@dataclass(frozen=True)
class PendingToolApprovalPlan:
    call: ToolCallRequest
    calls: list[ToolCallRequest]
    policy_outcomes: list[ToolCallPolicyOutcome]
    policy_result: ToolPolicyResult


@dataclass(frozen=True)
class ToolRoundPolicyPlan:
    outcomes: list[ToolCallPolicyOutcome]
    pending_approval: PendingToolApprovalPlan | None
    # Active taint labels PER tool call (keyed by tool_call_id), captured at that call's authorize
    # point so it includes earlier same-round source labels. Tool execution and pause/resume reuse
    # the exact set the policy gated the call with, instead of rescanning or a pre-round snapshot.
    active_taint_labels: Mapping[str, frozenset[str]] = field(default_factory=dict)
    failure: Exception | None = None
