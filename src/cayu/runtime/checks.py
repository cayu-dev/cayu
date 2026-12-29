from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cayu.agents import AgentAuthoringState
from cayu.runtime.manifest import (
    AppManifest,
    ConnectionSlotManifest,
    FrozenJsonObject,
    ToolManifest,
)
from cayu.runtime.service_manifest import (
    PlaceholderReason,
    PublicServiceManifest,
    RuntimeStoreDurability,
    ServiceMode,
)
from cayu.tools._terminal_bounds import UNBOUNDED_TOOL_ADVICE
from cayu.tools.gateway import tool_input_schema_supported
from cayu.tools.policy import ANY_TAINT_LABEL

CHECK_REPORT_SCHEMA_VERSION = "2"
AVAILABLE_CHECK_TAGS = frozenset({"authoring", "configuration", "deploy", "providers", "security"})
BUILTIN_DIAGNOSTIC_CODES = (
    "AGENT_ENVIRONMENT_NOT_FOUND",
    "AGENT_GENERATED_TRACER_BULLET_UNFINISHED",
    "AGENT_PROVIDER_AMBIGUOUS",
    "AGENT_PROVIDER_NOT_FOUND",
    "AGENT_WORKFLOW_COMMAND_POLICY_NOT_REGISTERED",
    "AGENT_WORKFLOW_RUNNER_NOT_REGISTERED",
    "AGENT_WORKFLOW_TOOL_NOT_REGISTERED",
    "AGENT_WORKFLOW_WORKSPACE_NOT_REGISTERED",
    "APP_NO_AGENTS",
    "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL",
    "EVALS_PROJECT_IDENTITY_NOT_CONFIGURED",
    "EVALS_PROJECT_STORE_NOT_CONFIGURED",
    "EVALS_SERVICE_FACTORY_CONTEXT_MIGRATION_REQUIRED",
    "EXTERNAL_TOOL_APPLICATION_OWNED",
    "EXTERNAL_TOOL_COVERAGE_UNKNOWN",
    "EXTERNAL_TOOL_UNGUARDED",
    "MODEL_SETTING_DEPRECATED",
    "PUBLIC_SERVICE_DEVELOPMENT_MODE",
    "PUBLIC_SERVICE_IDENTITY_STORE_NOT_DURABLE",
    "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
    "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
    "PUBLIC_SERVICE_SESSION_STORE_NOT_DURABLE",
    "PUBLIC_SERVICE_TASK_STORE_NOT_DURABLE",
    "PUBLIC_SERVICE_TASK_STORE_REQUIRED",
    "TOOL_INPUT_SCHEMA_UNCONSTRAINED",
    "TOOL_INPUT_SCHEMA_RUNTIME_UNSUPPORTED",
    "TOOL_APPROVAL_VALIDITY_RULE",
    "TOOL_HOLD_ASKS_IN_CONVERSATION",
    "TOOL_TERMINAL_PAYLOAD_UNBOUNDED",
    "TOOL_KNOWLEDGE_STORE_UNAVAILABLE",
    "TOOL_POLICY_SETTING_ALLOWS",
    "TOOL_POLICY_SETTING_DEFAULT_ALLOWS",
    "TOOL_POLICY_SETTING_INVALID",
    "TOOL_PROPOSAL_ONLY_EXPOSED",
    "UNTRUSTED_SOURCE_UNTAINTED",
)
# Every code `check_public_service_deployment` reports. `cayu serve` refuses to start a
# production public service while any of them is reported.
PUBLIC_SERVICE_DEPLOYMENT_CODES = frozenset(
    {
        "PUBLIC_SERVICE_DEVELOPMENT_MODE",
        "PUBLIC_SERVICE_IDENTITY_STORE_NOT_DURABLE",
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
        "PUBLIC_SERVICE_SESSION_STORE_NOT_DURABLE",
        "PUBLIC_SERVICE_TASK_STORE_NOT_DURABLE",
        "PUBLIC_SERVICE_TASK_STORE_REQUIRED",
    }
)
_WORKSPACE_TOOL_NAMES = frozenset(
    {
        "apply_patch",
        "delete_file",
        "edit_file",
        "list_files",
        "read_file",
        "run_check",
        "search_text",
        "write_file",
    }
)
_RUNNER_TOOL_NAMES = frozenset({"exec_command", "git_changes", "run_check"})
_ASK_USER_SYMBOL = "cayu.tools.user_input:UserInputTool"


class DiagnosticSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ProjectDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: DiagnosticSeverity
    subject: str
    path: str
    message: str
    hint: str | None = None
    tags: tuple[str, ...] = ()
    parameters: FrozenJsonObject = Field(default_factory=lambda: MappingProxyType({}))
    documentation_anchor: str | None = None
    verification_command: str


class ServiceCheckEvidence(BaseModel):
    """Bounded claims for the maintained public-service deployment path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    control_plane_access: Literal["not_evaluated", "verified_authenticated", "verified_unsafe"]
    service_contract: Literal["not_declared", "verified_maintained"]
    application_security: Literal["not_evaluated", "generated_suite_required"]
    configuration: Literal["not_applicable", "supported", "unsupported"]
    host_owned_behavior: Literal["unverified_outside_contract"]
    security_verification_command: Literal["pytest -q tests/test_public_service_security.py"]


@dataclass(frozen=True, slots=True)
class ProjectControlPlaneCheckEvidence:
    """Safe project-bootstrap facts supplied by the CLI without runtime objects."""

    project_identity_configured: bool
    eval_store_configured: bool
    service_context: Literal["not_applicable", "attached", "migration_required"]

    def __post_init__(self) -> None:
        if type(self.project_identity_configured) is not bool:
            raise TypeError("project_identity_configured must be a bool.")
        if type(self.eval_store_configured) is not bool:
            raise TypeError("eval_store_configured must be a bool.")


class ProjectCheckReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["2"] = CHECK_REPORT_SCHEMA_VERSION
    manifest_fingerprint: str
    diagnostics: tuple[ProjectDiagnostic, ...]
    service_evidence: ServiceCheckEvidence
    # Every code this Runtime's built-in checks can report, so a reader can tell a check
    # that found nothing from one this Runtime doesn't have.
    diagnostic_codes: tuple[str, ...] = BUILTIN_DIAGNOSTIC_CODES
    # The application's connection slots as its Cloud registration declares them, empty when
    # it declares none; absent when the application didn't load, so its slots aren't known.
    connection_slots: tuple[ConnectionSlotManifest, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def check_manifest(
    manifest: AppManifest,
    *,
    service_manifest: PublicServiceManifest | None = None,
    project_control_plane: ProjectControlPlaneCheckEvidence | None = None,
    tags: frozenset[str] | None = None,
    deploy_only: bool = False,
    model_agents: bool = True,
) -> ProjectCheckReport:
    """Run deterministic, side-effect-free checks over an application manifest."""

    if not isinstance(manifest, AppManifest):
        raise TypeError("check_manifest requires an AppManifest.")
    if (
        project_control_plane is not None
        and type(project_control_plane) is not ProjectControlPlaneCheckEvidence
    ):
        raise TypeError("project_control_plane must be ProjectControlPlaneCheckEvidence or None.")
    if type(model_agents) is not bool:
        raise TypeError("model_agents must be a bool.")
    requested_tags = frozenset() if tags is None else frozenset(tags)
    unknown = requested_tags - AVAILABLE_CHECK_TAGS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown check tags: {names}.")

    diagnostics: list[ProjectDiagnostic] = [
        ProjectDiagnostic(
            code="EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL",
            severity=DiagnosticSeverity.WARNING,
            subject=component,
            path=f"{component}.execution_profile_identity",
            message=(
                f"{component} has no stable execution identity; its sessions cannot continue in "
                "another process (resume, approval, and recovery fail after a restart), and eval "
                "baselines cannot be compared across agent restarts or deploys."
            ),
            hint=(
                "Declare execution_profile_identity=ExecutionProfileBehaviorIdentity("
                "name=..., behavior_version=..., implementation_version=...) on ToolSpec or "
                "EnvironmentSpec, or expose the same identity from the component's "
                "execution_profile_identity property. Existing sessions stored without an "
                "identity are not retroactively repaired; for evals, run and approve a new "
                "baseline."
            ),
            tags=("authoring", "configuration", "deploy"),
            documentation_anchor="cayu guide diagnostics#eval-execution-identity-process-local",
            verification_command="cayu check --json",
        )
        for component in manifest._undeclared_execution_identities
    ]
    if service_manifest is not None:
        diagnostics.extend(_check_public_service(service_manifest, deploy=deploy_only))
    if model_agents and not manifest.agents:
        diagnostics.append(
            ProjectDiagnostic(
                code="APP_NO_AGENTS",
                severity=DiagnosticSeverity.ERROR,
                subject="application",
                path="agents",
                message="The application does not register an agent.",
                hint=(
                    "Register at least one AgentSpec with CayuApp.register_agent(), or set "
                    "[tool.cayu].model_agents = false in pyproject.toml when nothing in the "
                    "application calls a model."
                ),
                tags=("authoring", "configuration"),
                documentation_anchor="cayu guide diagnostics#app-no-agents",
                verification_command="cayu check --json",
            )
        )

    setting_keys = (
        frozenset()
        if manifest.settings is None
        else {item.key for item in manifest.settings.settings}
    )
    for agent in manifest.agents:
        if agent.authoring_state is AgentAuthoringState.UNFINISHED_GENERATED_TRACER_BULLET:
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_GENERATED_TRACER_BULLET_UNFINISHED",
                    severity=DiagnosticSeverity.WARNING,
                    subject=f"agent:{agent.name}",
                    path=f"agents.{agent.name}.authoring_state",
                    message=(
                        f"Agent '{agent.name}' is still marked as an unfinished generated "
                        "tracer bullet; generated placeholder behavior is not domain completion."
                    ),
                    hint=(
                        "Replace the domain system prompt, tool schema and body, runtime test "
                        "inputs and assertions, and trajectory eval behavior and assertions; "
                        "then remove the authoring_state marker and its unused import."
                    ),
                    tags=("authoring", "deploy"),
                    parameters={
                        "agent": agent.name,
                        "authoring_state": str(agent.authoring_state),
                    },
                    documentation_anchor=(
                        "cayu guide diagnostics#agent-generated-tracer-bullet-unfinished"
                    ),
                    verification_command=(
                        "cayu inspect --json && cayu check --fail-on warning --json"
                    ),
                )
            )
        if f"agent.{agent.name}.model" in setting_keys:
            diagnostics.append(
                ProjectDiagnostic(
                    code="MODEL_SETTING_DEPRECATED",
                    severity=DiagnosticSeverity.WARNING,
                    subject=f"agent:{agent.name}",
                    path=f"settings.agent.{agent.name}.model",
                    message=(
                        f"Agent '{agent.name}' chooses its model with the deprecated "
                        "model_setting(); it is removed after the deprecation window."
                    ),
                    hint=(
                        "Declare a model slot with app.require_model(SLOT, default=MODEL), "
                        "register the agent with model_slot=SLOT, and drop model_setting() "
                        "from its settings."
                    ),
                    tags=("authoring", "configuration"),
                    parameters={"agent": agent.name},
                    documentation_anchor="cayu guide diagnostics#model-setting-deprecated",
                    verification_command="cayu check --fail-on warning --json",
                )
            )
        if agent.provider_resolution == "missing" and (
            model_agents or agent.configured_provider is not None
        ):
            provider_name = agent.configured_provider or "<default>"
            hint = (
                f"Register provider '{provider_name}' or change {agent.name}.provider_name."
                if agent.configured_provider is not None
                else (
                    "Register a default provider or configure this agent's provider_name, "
                    "or set [tool.cayu].model_agents = false in pyproject.toml when nothing "
                    "in the application calls a model."
                )
            )
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_PROVIDER_NOT_FOUND",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"agent:{agent.name}",
                    path=f"agents.{agent.name}.configured_provider",
                    message=(
                        f"Agent '{agent.name}' cannot resolve model provider '{provider_name}'."
                    ),
                    hint=hint,
                    tags=("configuration", "providers"),
                    parameters={"agent": agent.name, "provider": provider_name},
                    documentation_anchor="cayu guide diagnostics#agent-provider-not-found",
                    verification_command="cayu inspect --json && cayu check --json",
                )
            )
        if agent.default_environment is not None and agent.default_environment not in {
            environment.name for environment in manifest.environments
        }:
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_ENVIRONMENT_NOT_FOUND",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"agent:{agent.name}",
                    path=f"agents.{agent.name}.default_environment",
                    message=(
                        f"Agent '{agent.name}' defaults to environment "
                        f"'{agent.default_environment}', which is not registered."
                    ),
                    hint=(
                        f"Register environment '{agent.default_environment}' or change the "
                        f"environment_name passed to register_agent for '{agent.name}'."
                    ),
                    tags=("configuration",),
                    parameters={
                        "agent": agent.name,
                        "environment": agent.default_environment,
                    },
                    documentation_anchor="cayu guide diagnostics#agent-environment-not-found",
                    verification_command="cayu inspect --json && cayu check --json",
                )
            )
        if agent.provider_resolution == "ambiguous":
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_PROVIDER_AMBIGUOUS",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"agent:{agent.name}",
                    path=f"agents.{agent.name}.model",
                    message=(
                        f"Agent '{agent.name}' model '{agent.model}' matches multiple providers: "
                        f"{', '.join(agent.provider_candidates)}."
                    ),
                    hint=f"Set {agent.name}.provider_name explicitly or make model patterns disjoint.",
                    tags=("configuration", "providers"),
                    parameters={
                        "agent": agent.name,
                        "model": agent.model,
                        "providers": list(agent.provider_candidates),
                    },
                    documentation_anchor="cayu guide diagnostics#agent-provider-ambiguous",
                    verification_command="cayu inspect --json && cayu check --json",
                )
            )

        registered_tool_names = tuple(tool.name for tool in agent.tools)
        registered_tool_set = frozenset(registered_tool_names)
        for workflow_tool_name in agent.workflow_tool_names:
            if workflow_tool_name in registered_tool_set:
                continue
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_WORKFLOW_TOOL_NOT_REGISTERED",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"agent:{agent.name}",
                    path=(f"agents.{agent.name}.workflow_tool_names.{workflow_tool_name}"),
                    message=(
                        f"Agent '{agent.name}' declares workflow tool '{workflow_tool_name}', "
                        "but that tool is not registered for the agent."
                    ),
                    hint=(
                        "Use the exact registered tool name in the machine-checkable workflow "
                        "contract, or register the intended tool for this agent."
                    ),
                    tags=("authoring", "configuration", "deploy"),
                    parameters={
                        "agent": agent.name,
                        "workflow_tool": workflow_tool_name,
                        "registered_tools": list(registered_tool_names),
                    },
                    documentation_anchor=(
                        "cayu guide diagnostics#agent-workflow-tool-not-registered"
                    ),
                    verification_command="cayu inspect --json && cayu check --json",
                )
            )

        registered_workflow_tools = registered_tool_set.intersection(agent.workflow_tool_names)
        workspace_workflow_tools = sorted(
            registered_workflow_tools.intersection(_WORKSPACE_TOOL_NAMES)
        )
        if workspace_workflow_tools and not _has_workspace_provider(manifest):
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_WORKFLOW_WORKSPACE_NOT_REGISTERED",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"agent:{agent.name}",
                    path=(f"agents.{agent.name}.workflow_tool_names.{workspace_workflow_tools[0]}"),
                    message=(
                        f"Agent '{agent.name}' requires workspace-backed workflow tools, "
                        "but no static workspace or environment factory is registered."
                    ),
                    hint=(
                        "Register an Environment with a Workspace, or register an "
                        "EnvironmentFactory that creates one for the session."
                    ),
                    tags=("authoring", "configuration", "deploy"),
                    parameters={
                        "agent": agent.name,
                        "workflow_tools": workspace_workflow_tools,
                    },
                    documentation_anchor=(
                        "cayu guide diagnostics#agent-workflow-workspace-not-registered"
                    ),
                    verification_command="cayu inspect --json && cayu check --json",
                )
            )

        runner_workflow_tools = sorted(registered_workflow_tools.intersection(_RUNNER_TOOL_NAMES))
        if runner_workflow_tools and not _has_runner_provider(manifest):
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_WORKFLOW_RUNNER_NOT_REGISTERED",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"agent:{agent.name}",
                    path=(f"agents.{agent.name}.workflow_tool_names.{runner_workflow_tools[0]}"),
                    message=(
                        f"Agent '{agent.name}' requires runner-backed workflow tools, "
                        "but no static runner or environment factory is registered."
                    ),
                    hint=(
                        "Register an Environment with a Runner, or register an "
                        "EnvironmentFactory that creates one for the session."
                    ),
                    tags=("authoring", "configuration", "deploy"),
                    parameters={
                        "agent": agent.name,
                        "workflow_tools": runner_workflow_tools,
                    },
                    documentation_anchor=(
                        "cayu guide diagnostics#agent-workflow-runner-not-registered"
                    ),
                    verification_command="cayu inspect --json && cayu check --json",
                )
            )

        guarded_command_tools = (
            tool
            for tool in agent.tools
            if tool.name in {"exec_command", "run_check"} and tool.name in registered_workflow_tools
        )
        for guarded_command_tool in guarded_command_tools:
            if guarded_command_tool.command_policy is not None:
                continue
            tool_name = guarded_command_tool.name
            diagnostics.append(
                ProjectDiagnostic(
                    code="AGENT_WORKFLOW_COMMAND_POLICY_NOT_REGISTERED",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"tool:{agent.name}/{tool_name}",
                    path=f"agents.{agent.name}.tools.{tool_name}.command_policy",
                    message=(
                        f"Agent '{agent.name}' requires {tool_name} in its workflow, "
                        "but the tool has no enforcing CommandPolicy."
                    ),
                    hint=(
                        "Attach a deny-by-default CommandPolicy such as "
                        "ProcessCommandPolicy or GitCommandPolicy."
                    ),
                    tags=("authoring", "deploy", "security"),
                    parameters={"agent": agent.name, "tool": tool_name},
                    documentation_anchor=(
                        "cayu guide diagnostics#agent-workflow-command-policy-not-registered"
                    ),
                    verification_command=("cayu inspect --json && cayu check --deploy --json"),
                )
            )

        opaque: dict[str, list[str]] = {}
        owned: dict[str, list[str]] = {}
        for tool in agent.tools:
            if not tool_input_schema_supported(tool.model_dump(mode="json")["input_schema"]):
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_INPUT_SCHEMA_RUNTIME_UNSUPPORTED",
                        severity=DiagnosticSeverity.WARNING,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}.input_schema",
                        message="Runtime argument validation requires a locally resolvable Draft 2020-12 schema.",
                        hint="Update the schema; until then the tool retains responsibility for argument validation.",
                        tags=("authoring", "configuration"),
                        documentation_anchor="cayu guide diagnostics#tool-input-schema-runtime-unsupported",
                        verification_command="cayu check --json",
                    )
                )
            if tool._never_held_because is not None:
                planned = ", ".join(f"'{name}'" for name in tool._held_planned_runs)
                held = (
                    f"runs of {planned} that '{tool.name}' plans"
                    if planned
                    else f"calls of '{tool.name}'"
                )
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_HOLD_ASKS_IN_CONVERSATION",
                        severity=DiagnosticSeverity.INFO,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}.policy_coverage",
                        message=(
                            f"The tool policy holds {held}, but this tool can't "
                            f"be held: {tool._never_held_because}. Its calls ask for an approval "
                            "in the conversation, which waits until a person decides."
                        ),
                        hint=(
                            "Set runs_in_any_session = True on the tool class only if a call "
                            "means the same in another session. Otherwise expect the "
                            "conversation to wait for this tool."
                        ),
                        tags=("authoring", "configuration"),
                        parameters={"agent": agent.name, "tool": tool.name},
                        documentation_anchor="cayu guide diagnostics#tool-hold-asks-in-conversation",
                        verification_command="cayu check --json",
                    )
                )
            if tool.approval_validity_rules:
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_APPROVAL_VALIDITY_RULE",
                        severity=DiagnosticSeverity.INFO,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}.approval_validity_rules",
                        message=(
                            f"Tool '{tool.name}' has validity rules under REQUIRE_APPROVAL or HOLD: "
                            + ", ".join(tool.approval_validity_rules)
                            + ". Invalid arguments are always denied."
                        ),
                        hint="Correct invalid calls; approval applies only to authority violations.",
                        tags=("authoring", "security"),
                        documentation_anchor="cayu guide diagnostics#tool-approval-validity-rule",
                        verification_command="cayu check --json",
                    )
                )
            if not tool.input_schema:
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_INPUT_SCHEMA_UNCONSTRAINED",
                        severity=DiagnosticSeverity.WARNING,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}.input_schema",
                        message=(
                            f"Tool '{tool.name}' uses an empty object, which is valid JSON "
                            "Schema but accepts every JSON value."
                        ),
                        hint=(
                            "Declare the tool's expected object properties, required fields, "
                            "and additionalProperties behavior in ToolSpec.input_schema or "
                            "the Tool.schema property."
                        ),
                        tags=("authoring", "deploy"),
                        parameters={"agent": agent.name, "tool": tool.name},
                        documentation_anchor=(
                            "cayu guide diagnostics#tool-input-schema-unconstrained"
                        ),
                        verification_command=(
                            "cayu inspect --json && cayu check --fail-on warning --json"
                        ),
                    )
                )
            if tool._knowledge_store_unavailable:
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_KNOWLEDGE_STORE_UNAVAILABLE",
                        severity=DiagnosticSeverity.WARNING,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}",
                        message=(
                            f"Tool '{tool.name}' needs a knowledge store, but agent "
                            f"'{agent.name}' runs by default in an environment that has none, "
                            "so every call fails with missing_knowledge_store."
                        ),
                        hint=(
                            "Tools get their knowledge store from the environment they run "
                            "in. Pass knowledge_store= to the Environment or environment "
                            "factory, or inherit_app_knowledge=True to "
                            "register_coding_environment to use the app's store and scope."
                        ),
                        tags=("configuration",),
                        parameters={"agent": agent.name, "tool": tool.name},
                        documentation_anchor=(
                            "cayu guide diagnostics#tool-knowledge-store-unavailable"
                        ),
                        verification_command="cayu check --json",
                    )
                )
            if tool._proposal_only_exposed:
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_PROPOSAL_ONLY_EXPOSED",
                        severity=DiagnosticSeverity.ERROR,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}.offered_to_model",
                        message=(
                            f"Tool '{tool.name}' is proposal-only, but the agent's tool exposure "
                            "policy names it. A proposal-only tool is never offered to the "
                            "model, so every model step of this agent fails."
                        ),
                        hint=(
                            "Remove the tool from the exposure policy, or register it in "
                            "register_agent(tools=...) if the model should be able to call it."
                        ),
                        tags=("configuration", "security"),
                        parameters={"agent": agent.name, "tool": tool.name},
                        documentation_anchor="cayu guide diagnostics#tool-proposal-only-exposed",
                        verification_command="cayu check --json",
                    )
                )
            if tool._terminal_payload_bound_undeclared:
                diagnostics.append(
                    ProjectDiagnostic(
                        code="TOOL_TERMINAL_PAYLOAD_UNBOUNDED",
                        severity=DiagnosticSeverity.WARNING,
                        subject=f"tool:{agent.name}/{tool.name}",
                        path=f"agents.{agent.name}.tools.{tool.name}.max_terminal_payload_bytes",
                        message=(
                            f"Tool '{tool.name}' declares no max_terminal_payload_bytes, so "
                            "every call reserves the largest terminal result Cayu can store "
                            "from the terminal publication capacity shared by "
                            "every session in the process."
                        ),
                        hint=(
                            "Declare ToolSpec(max_terminal_payload_bytes=...) as the largest "
                            "result the tool returns. A bound below 64 KiB reserves 64 KiB. "
                            + UNBOUNDED_TOOL_ADVICE
                        ),
                        tags=("authoring", "deploy"),
                        parameters={"agent": agent.name, "tool": tool.name},
                        documentation_anchor=(
                            "cayu guide diagnostics#tool-terminal-payload-unbounded"
                        ),
                        verification_command="cayu check --fail-on warning --json",
                    )
                )
            diagnostics.extend(_setting_policy_diagnostics(agent.name, tool))
            if (
                tool.effect != "external"
                or tool.policy_coverage
                in {
                    "conditional",
                    "denied",
                    "approval_required",
                }
                # Naming the tool in an allowlist is a deliberate authorization.
                or (tool.policy_coverage == "allowed" and tool._policy_allows_explicitly)
                # The built-in ask_user always pauses for the user before
                # anything happens; the person answering is the guard.
                or (
                    tool.implementation_provenance.kind == "built_in"
                    and tool.implementation_provenance.symbol == _ASK_USER_SYMBOL
                )
            ):
                continue
            if tool.policy_coverage == "unknown":
                undescribed = owned if tool._application_owned else opaque
                undescribed.setdefault(tool._opaque_policy or agent.tool_policy, []).append(
                    tool.name
                )
                continue
            diagnostics.append(
                ProjectDiagnostic(
                    code="EXTERNAL_TOOL_UNGUARDED",
                    severity=DiagnosticSeverity.ERROR,
                    subject=f"tool:{agent.name}/{tool.name}",
                    path=f"agents.{agent.name}.tools.{tool.name}.policy_coverage",
                    message=(
                        f"External-effect tool '{tool.name}' has effective policy coverage "
                        f"'{tool.policy_coverage}' under {agent.tool_policy}."
                    ),
                    hint=(
                        "Register an enforcing ToolPolicy, such as "
                        "EnvironmentScopedToolPolicy for pre-authorized environment scopes or "
                        "AlwaysRequireApprovalToolPolicy for per-call approval."
                    ),
                    tags=("deploy", "security"),
                    parameters={
                        "agent": agent.name,
                        "tool": tool.name,
                        "policy": agent.tool_policy,
                        "coverage": tool.policy_coverage,
                    },
                    documentation_anchor="cayu guide diagnostics#external-tool-unguarded",
                    verification_command="cayu inspect --json && cayu check --deploy --json",
                )
            )
        for policy, tool_names in sorted(owned.items()):
            tools = ", ".join(f"'{name}'" for name in tool_names)
            plural = "s" if len(tool_names) > 1 else ""
            diagnostics.append(
                ProjectDiagnostic(
                    code="EXTERNAL_TOOL_APPLICATION_OWNED",
                    severity=DiagnosticSeverity.INFO,
                    subject=(
                        f"tool:{agent.name}/{tool_names[0]}"
                        if len(tool_names) == 1
                        else f"agent:{agent.name}"
                    ),
                    path=(
                        f"agents.{agent.name}.tools.{tool_names[0]}.policy_coverage"
                        if len(tool_names) == 1
                        else f"agents.{agent.name}.tool_policy"
                    ),
                    message=(
                        f"{policy} declares that it decides external-effect tool{plural} "
                        f"{tools} by the application's own rules. Cayu enforces what it "
                        "returns but can't verify those rules."
                    ),
                    hint=(
                        "Keep the application's authorization tested. Remove the tool from "
                        "application_owned_tools to have Cayu require a describable policy "
                        "again."
                    ),
                    tags=("deploy", "security"),
                    parameters={
                        "agent": agent.name,
                        "tool": tool_names[0],
                        "tools": list(tool_names),
                        "policy": policy,
                        "coverage": "unknown",
                    },
                    documentation_anchor="cayu guide diagnostics#external-tool-application-owned",
                    verification_command="cayu inspect --json && cayu check --deploy --json",
                )
            )
        for policy, tool_names in sorted(opaque.items()):
            tools = ", ".join(f"'{name}'" for name in tool_names)
            diagnostics.append(
                ProjectDiagnostic(
                    code="EXTERNAL_TOOL_COVERAGE_UNKNOWN",
                    severity=DiagnosticSeverity.ERROR,
                    subject=(
                        f"tool:{agent.name}/{tool_names[0]}"
                        if len(tool_names) == 1
                        else f"agent:{agent.name}"
                    ),
                    path=(
                        f"agents.{agent.name}.tools.{tool_names[0]}.policy_coverage"
                        if len(tool_names) == 1
                        else f"agents.{agent.name}.tool_policy"
                    ),
                    message=(
                        f"{policy} decides external-effect tool{'s' if len(tool_names) > 1 else ''} "
                        f"{tools}, and its coverage cannot be verified statically."
                    ),
                    hint=(
                        "Register a statically describable policy with enforcing coverage for "
                        "these tools, or route only the tools that need custom logic to the "
                        "custom policy with ToolPolicyRouter; custom policy behavior remains "
                        "fail-closed."
                    ),
                    tags=("deploy", "security"),
                    parameters={
                        "agent": agent.name,
                        "tool": tool_names[0],
                        "tools": list(tool_names),
                        "policy": policy,
                        "coverage": "unknown",
                    },
                    documentation_anchor="cayu guide diagnostics#external-tool-coverage-unknown",
                    verification_command="cayu inspect --json && cayu check --deploy --json",
                )
            )
        diagnostics.extend(
            _untrusted_source_diagnostics(agent.name, agent.tool_policy, agent.tools)
        )

    if project_control_plane is not None:
        diagnostics.extend(_check_project_control_plane(project_control_plane))

    selected = [
        diagnostic
        for diagnostic in diagnostics
        if (not requested_tags or requested_tags.intersection(diagnostic.tags))
        and (not deploy_only or "deploy" in diagnostic.tags)
    ]
    unregistered_codes = {item.code for item in diagnostics} - set(BUILTIN_DIAGNOSTIC_CODES)
    if unregistered_codes:
        names = ", ".join(sorted(unregistered_codes))
        raise RuntimeError(f"Built-in checks emitted unregistered diagnostic codes: {names}.")
    selected.sort(key=lambda item: (item.code, item.path, item.subject))
    return ProjectCheckReport(
        manifest_fingerprint=manifest.fingerprint,
        diagnostics=tuple(selected),
        service_evidence=_service_evidence(service_manifest, diagnostics),
        connection_slots=manifest.connection_slots,
    )


def _untrusted_source_diagnostics(
    agent: str, policy: str, tools: tuple[ToolManifest, ...]
) -> list[ProjectDiagnostic]:
    """Untrusted-content sources whose content could steer an unapproved external tool.

    A declared source is covered when the agent's one ``TaintAwareToolPolicy`` takes it as
    a taint source and is the policy deciding every external-effect tool that can run
    without a person's approval, protecting each with one of the source's labels (or
    ``*``). A tool decided by a custom policy can't be shown to be protected, so it counts
    as unprotected.
    """

    # A source whose every call is denied brings nothing in.
    sources = [
        tool for tool in tools if tool.untrusted_content_source and tool.policy_coverage != "denied"
    ]
    exposed = [
        tool
        for tool in tools
        if tool.effect == "external"
        and tool.policy_coverage not in {"denied", "approval_required"}
        # An approval floor over a conditional policy: each call is denied or waits.
        and not tool._approval_floored
        and not (
            tool.implementation_provenance.kind == "built_in"
            and tool.implementation_provenance.symbol == _ASK_USER_SYMBOL
        )
    ]
    found: list[ProjectDiagnostic] = []
    for source in sources:
        labels = frozenset(source._taint_source_labels)
        unprotected = [
            tool.name
            for tool in exposed
            if not labels
            or tool._taint_protected_labels is None
            or not (
                ANY_TAINT_LABEL in tool._taint_protected_labels
                or labels.intersection(tool._taint_protected_labels)
            )
        ]
        if not unprotected:
            continue
        names = ", ".join(f"'{name}'" for name in unprotected)
        plural = "s" if len(unprotected) > 1 else ""
        found.append(
            ProjectDiagnostic(
                code="UNTRUSTED_SOURCE_UNTAINTED",
                severity=DiagnosticSeverity.WARNING,
                subject=f"tool:{agent}/{source.name}",
                path=f"agents.{agent}.tools.{source.name}.untrusted_content_source",
                message=(
                    f"Tool '{source.name}' brings untrusted content into agent '{agent}''s "
                    f"sessions, and afterwards external-effect tool{plural} {names} can still "
                    f"run without approval under {policy}: no taint policy takes "
                    f"'{source.name}' as a source and protects {'them' if plural else 'it'}."
                ),
                hint=(
                    "Register a TaintAwareToolPolicy with the tool in taint_sources and "
                    "each external-effect tool in protected_tools under one of its labels "
                    "(or '*'), deciding those tools (route them to it with "
                    "ToolPolicyRouter), or require approval for those tools."
                ),
                tags=("security",),
                parameters={
                    "agent": agent,
                    "tool": source.name,
                    "tools": unprotected,
                    "labels": sorted(labels),
                    "policy": policy,
                },
                documentation_anchor="cayu guide diagnostics#untrusted-source-untainted",
                verification_command="cayu check --tag security --json",
            )
        )
    return found


def _setting_policy_diagnostics(agent: str, tool: ToolManifest) -> list[ProjectDiagnostic]:
    """What a tool's SettingToolPolicy can't map, and when it lets the tool run unapproved."""

    facts = tool._setting_policy
    if facts is None:
        return []
    subject = f"tool:{agent}/{tool.name}"
    setting = facts.setting
    parameters = {"agent": agent, "tool": tool.name, "setting": setting}
    problem = facts.problem
    if problem is not None:
        return [
            ProjectDiagnostic(
                code="TOOL_POLICY_SETTING_INVALID",
                severity=DiagnosticSeverity.ERROR,
                subject=subject,
                path=f"agents.{agent}.tools.{tool.name}.policy_setting",
                message=f"Tool '{tool.name}' is decided by SettingToolPolicy, but {problem}",
                hint=(
                    "Declare the setting as an enum, or a map_setting with value_choices, and "
                    "map every choice to a decision, exactly."
                ),
                tags=("configuration", "security"),
                parameters=parameters,
                documentation_anchor="cayu guide diagnostics#tool-policy-setting-invalid",
                verification_command="cayu check --json",
            )
        ]
    found: list[ProjectDiagnostic] = []
    allowing = facts.allowing_values
    if allowing:
        key_argument = facts.key_argument
        values = " or ".join(str(value) for value in allowing)
        found.append(
            ProjectDiagnostic(
                code="TOOL_POLICY_SETTING_ALLOWS",
                severity=DiagnosticSeverity.INFO,
                subject=subject,
                path=f"agents.{agent}.tools.{tool.name}.policy_setting",
                message=(
                    f"{tool.name} runs without approval when {setting} is {values}"
                    + ("" if key_argument is None else f" for its {key_argument}")
                    + "."
                ),
                tags=("security",),
                parameters={**parameters, "values": list(allowing)},
                documentation_anchor="cayu guide diagnostics#tool-policy-setting-allows",
                verification_command="cayu check --json",
            )
        )
    if facts.default_allows and tool.effect == "external":
        found.append(
            ProjectDiagnostic(
                code="TOOL_POLICY_SETTING_DEFAULT_ALLOWS",
                severity=DiagnosticSeverity.WARNING,
                subject=subject,
                path=f"agents.{agent}.tools.{tool.name}.policy_setting",
                message=(
                    f"With nothing configured, {setting}'s default lets external-effect tool "
                    f"'{tool.name}' run without approval."
                ),
                hint=(
                    "Give the setting a default that requires approval or denies, so a new "
                    "deployment starts closed."
                ),
                tags=("deploy", "security"),
                parameters=parameters,
                documentation_anchor="cayu guide diagnostics#tool-policy-setting-default-allows",
                verification_command="cayu check --json",
            )
        )
    return found


def _check_project_control_plane(
    evidence: ProjectControlPlaneCheckEvidence,
) -> list[ProjectDiagnostic]:
    diagnostics: list[ProjectDiagnostic] = []
    if not evidence.project_identity_configured:
        diagnostics.append(
            ProjectDiagnostic(
                code="EVALS_PROJECT_IDENTITY_NOT_CONFIGURED",
                severity=DiagnosticSeverity.WARNING,
                subject="evals",
                path="project.name",
                message=(
                    "Automatic Evals target identity is unavailable because [project].name "
                    "is not configured."
                ),
                hint="Add a valid name under [project] in pyproject.toml.",
                tags=("configuration",),
                documentation_anchor=(
                    "cayu guide diagnostics#evals-project-identity-not-configured"
                ),
                verification_command="cayu check --json",
            )
        )
    if not evidence.eval_store_configured:
        diagnostics.append(
            ProjectDiagnostic(
                code="EVALS_PROJECT_STORE_NOT_CONFIGURED",
                severity=DiagnosticSeverity.WARNING,
                subject="evals",
                path="tool.cayu.session_store",
                message=("Production Evals persistence has no declared durable project store."),
                hint=(
                    "Configure [tool.cayu.session_store] or CAYU_DATABASE_URL; trusted local "
                    "development may use data/cayu.db automatically."
                ),
                tags=("configuration",),
                documentation_anchor=("cayu guide diagnostics#evals-project-store-not-configured"),
                verification_command="cayu check --json",
            )
        )
    if evidence.service_context == "migration_required":
        diagnostics.append(
            ProjectDiagnostic(
                code="EVALS_SERVICE_FACTORY_CONTEXT_MIGRATION_REQUIRED",
                severity=DiagnosticSeverity.WARNING,
                subject="service",
                path="service_factory.project_context",
                message=(
                    "The maintained service factory does not carry Cayu's framework-owned "
                    "project context into create_agent_service()."
                ),
                hint=(
                    "Run `cayu generate service-context`, review the generated edit, and "
                    "rerun `cayu check --json`."
                ),
                tags=("configuration",),
                documentation_anchor=(
                    "cayu guide diagnostics#evals-service-factory-context-migration-required"
                ),
                verification_command="cayu check --json",
            )
        )
    return diagnostics


def _settings_sentence(settings: tuple[str, ...]) -> str:
    names = " and ".join(settings)
    verb = "is" if len(settings) == 1 else "are"
    return f"Its authentication is configured by {names}, which {verb} not usable here."


def _invalid_setting_sentence(
    settings: tuple[str, ...], reason: PlaceholderReason
) -> tuple[str, str]:
    """What is wrong with a present setting, and how to fix it, without its value."""

    names = " and ".join(settings)
    verb = "is" if len(settings) == 1 else "are"
    if reason == "reused":
        subject = names or "Its authentication setting"
        return (
            f"{subject} reuses a credential another access policy already accepts, "
            "and one credential must not open both.",
            f"Give {names or 'that setting'} a value of its own that no other access "
            "policy accepts.",
        )
    if settings:
        return (
            f"{names} {verb} set but malformed.",
            f"Correct {names} where it is set; the finding does not show its value.",
        )
    return (
        "A setting that configures its authentication is set but malformed.",
        "Correct the setting that configures this access policy.",
    )


def _placeholder_access_diagnostic(
    *,
    code: str,
    path: str,
    surface: str,
    unsafe_message: str,
    settings: tuple[str, ...],
    reason: PlaceholderReason | None,
    hint: str,
    deploy: bool,
    verification: str,
) -> ProjectDiagnostic:
    """A fail-closed placeholder, reported by why the factory chose it.

    A placeholder whose settings are unset is what a fresh local checkout builds:
    a deploy error, or information outside `--deploy`. `cayu serve` and
    `cayu check --deploy` still refuse it. A placeholder chosen because a setting
    is present but malformed, or reuses another policy's credential, is an error in
    every check, so a typo is caught before deploy.
    """

    anchor = code.lower().replace("_", "-")
    reason = reason or "unset"
    named = f" {_settings_sentence(settings)}" if settings else ""
    if reason != "unset":
        problem, fix = _invalid_setting_sentence(settings, reason)
        message = f"{surface} stays closed because its authentication setting is invalid. {problem}"
        severity = DiagnosticSeverity.ERROR
        tags: tuple[str, ...] = ("deploy", "configuration", "security")
        full_hint = f"{fix} To authenticate another way: {hint}"
    elif deploy:
        message = f"{unsafe_message}{named}"
        severity = DiagnosticSeverity.ERROR
        tags = ("deploy", "security")
        full_hint = (
            f"Set {' and '.join(settings)} to a valid value in the deployment's environment, "
            f"usually as a secret. To authenticate another way: {hint}"
            if settings
            else hint
        )
    else:
        message = (
            f"{surface} has no production authentication yet, so it stays closed. That is "
            f"expected locally; `cayu check --deploy` and `cayu serve` refuse it.{named}"
        )
        severity = DiagnosticSeverity.INFO
        tags = ("configuration", "security")
        full_hint = (
            f"Nothing to do for local development. Before deploying, set {' and '.join(settings)}."
            if settings
            else f"Nothing to do for local development. Before deploying: {hint}"
        )
    return ProjectDiagnostic(
        code=code,
        severity=severity,
        subject="public_service",
        path=path,
        message=message,
        hint=full_hint,
        tags=tags,
        parameters={
            "configured": "placeholder",
            "settings": list(settings),
            "reason": reason,
            "deploy": deploy,
        },
        documentation_anchor=f"cayu guide diagnostics#{anchor}",
        verification_command=verification,
    )


def _check_public_service(
    manifest: PublicServiceManifest, *, deploy: bool = True
) -> list[ProjectDiagnostic]:
    """Findings for a maintained service; *deploy* False lets unset placeholders through.

    A fail-closed placeholder access policy whose settings are unset is what a fresh
    checkout builds. Outside `cayu check --deploy` it is reported as information. A
    placeholder chosen because a setting is malformed or reused, every other finding,
    and every finding with *deploy*, stays an error.
    """

    if not isinstance(manifest, PublicServiceManifest):
        raise TypeError("service_manifest must be a PublicServiceManifest.")
    diagnostics: list[ProjectDiagnostic] = []
    verification = "cayu check --deploy --fail-on warning --json"
    if manifest.mode is not ServiceMode.PRODUCTION:
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_DEVELOPMENT_MODE",
                severity=DiagnosticSeverity.WARNING,
                subject="public_service",
                path="service.mode",
                message="The maintained public service is assembled in development mode.",
                hint="Build and serve the service with mode='production'.",
                tags=("deploy", "security"),
                documentation_anchor="cayu guide diagnostics#public-service-development-mode",
                verification_command=verification,
            )
        )
    if manifest.product_access == "placeholder":
        diagnostics.append(
            _placeholder_access_diagnostic(
                code="PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
                path="service.product_access",
                surface="The product API",
                unsafe_message=(
                    "The product API does not use configured production authentication."
                ),
                settings=manifest.product_access_settings,
                reason=manifest.product_access_reason,
                hint="Configure AuthenticatedProductAccess with trusted tenant resolution.",
                deploy=deploy,
                verification=verification,
            )
        )
    elif manifest.product_access != "authenticated":
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
                severity=DiagnosticSeverity.ERROR,
                subject="public_service",
                path="service.product_access",
                message="The product API does not use configured production authentication.",
                hint="Configure AuthenticatedProductAccess with trusted tenant resolution.",
                tags=("deploy", "security"),
                parameters={"configured": manifest.product_access},
                documentation_anchor="cayu guide diagnostics#public-service-product-access-unsafe",
                verification_command=verification,
            )
        )
    if manifest.operator_access == "placeholder":
        diagnostics.append(
            _placeholder_access_diagnostic(
                code="PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
                path="service.operator_access",
                surface="The Cayu Developer dashboard",
                unsafe_message="The Cayu Developer dashboard is not authenticated.",
                settings=manifest.operator_access_settings,
                reason=manifest.operator_access_reason,
                hint="Configure AuthenticatedAccess as the separate operator_access policy.",
                deploy=deploy,
                verification=verification,
            )
        )
    elif manifest.operator_access != "authenticated":
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
                severity=DiagnosticSeverity.ERROR,
                subject="public_service",
                path="service.operator_access",
                message="The Cayu Developer dashboard is not authenticated.",
                hint="Configure AuthenticatedAccess as the separate operator_access policy.",
                tags=("deploy", "security"),
                parameters={"configured": manifest.operator_access},
                documentation_anchor="cayu guide diagnostics#public-service-operator-access-unsafe",
                verification_command=verification,
            )
        )
    if manifest.identity_store != "durable":
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_IDENTITY_STORE_NOT_DURABLE",
                severity=DiagnosticSeverity.ERROR,
                subject="public_service",
                path="service.identity_store",
                message="The product identity mapping uses development-only state.",
                hint="Use durable application-owned tenant-qualified product storage.",
                tags=("deploy", "security"),
                parameters={"configured": manifest.identity_store.value},
                documentation_anchor=(
                    "cayu guide diagnostics#public-service-identity-store-not-durable"
                ),
                verification_command=verification,
            )
        )
    if manifest.runtime_session_store is not RuntimeStoreDurability.DURABLE:
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_SESSION_STORE_NOT_DURABLE",
                severity=DiagnosticSeverity.ERROR,
                subject="public_service",
                path="service.runtime_session_store",
                message="The public agent service uses a non-durable Cayu session store.",
                hint="Construct CayuApp with a durable SessionStore for public service work.",
                tags=("deploy", "security"),
                parameters={"configured": manifest.runtime_session_store.value},
                documentation_anchor=(
                    "cayu guide diagnostics#public-service-session-store-not-durable"
                ),
                verification_command=verification,
            )
        )
    if manifest.runtime_task_store == "missing":
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_TASK_STORE_REQUIRED",
                severity=DiagnosticSeverity.ERROR,
                subject="public_service",
                path="service.runtime_task_store",
                message="The public agent service has no Cayu task store.",
                hint="Construct CayuApp with a durable TaskStore for public service work.",
                tags=("deploy", "security"),
                documentation_anchor="cayu guide diagnostics#public-service-task-store-required",
                verification_command=verification,
            )
        )
    elif manifest.runtime_task_store is not RuntimeStoreDurability.DURABLE:
        diagnostics.append(
            ProjectDiagnostic(
                code="PUBLIC_SERVICE_TASK_STORE_NOT_DURABLE",
                severity=DiagnosticSeverity.ERROR,
                subject="public_service",
                path="service.runtime_task_store",
                message="The public agent service uses a non-durable Cayu task store.",
                hint="Construct CayuApp with a durable TaskStore for public service work.",
                tags=("deploy", "security"),
                parameters={"configured": manifest.runtime_task_store.value},
                documentation_anchor=(
                    "cayu guide diagnostics#public-service-task-store-not-durable"
                ),
                verification_command=verification,
            )
        )
    return diagnostics


def check_public_service_deployment(
    manifest: PublicServiceManifest,
) -> tuple[ProjectDiagnostic, ...]:
    """Return stable fail-closed findings for a maintained service manifest."""

    return tuple(_check_public_service(manifest))


def _service_evidence(
    manifest: PublicServiceManifest | None,
    diagnostics: list[ProjectDiagnostic],
) -> ServiceCheckEvidence:
    if manifest is None:
        return ServiceCheckEvidence(
            control_plane_access="not_evaluated",
            service_contract="not_declared",
            application_security="not_evaluated",
            configuration="not_applicable",
            host_owned_behavior="unverified_outside_contract",
            security_verification_command="pytest -q tests/test_public_service_security.py",
        )
    configured = not any(item.code in PUBLIC_SERVICE_DEPLOYMENT_CODES for item in diagnostics)
    return ServiceCheckEvidence(
        control_plane_access=(
            "verified_authenticated"
            if manifest.operator_access == "authenticated"
            else "verified_unsafe"
        ),
        service_contract="verified_maintained",
        application_security="generated_suite_required",
        configuration="supported" if configured else "unsupported",
        host_owned_behavior="unverified_outside_contract",
        security_verification_command="pytest -q tests/test_public_service_security.py",
    )


def _has_workspace_provider(manifest: AppManifest) -> bool:
    return any(
        environment.workspace is not None or environment.factory_backed
        for environment in manifest.environments
    )


def _has_runner_provider(manifest: AppManifest) -> bool:
    return any(
        environment.runner is not None or environment.factory_backed
        for environment in manifest.environments
    )


def severity_at_least(value: DiagnosticSeverity, threshold: DiagnosticSeverity) -> bool:
    rank = {
        DiagnosticSeverity.INFO: 0,
        DiagnosticSeverity.WARNING: 1,
        DiagnosticSeverity.ERROR: 2,
    }
    return rank[value] >= rank[threshold]
